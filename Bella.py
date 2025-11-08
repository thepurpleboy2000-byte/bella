# ------------------------------------------------------------
# QR Mover + Crop – MULTIPLE PDF UPLOAD (Direct, No ZIP)
# ------------------------------------------------------------
import streamlit as st
import fitz
import cv2
import numpy as np
import os
import gc
import tempfile
from io import BytesIO

st.set_page_config(page_title="QR Mover Pro", layout="centered")
st.title("QR Mover + Multi-PDF Processor")
st.caption("Drag & drop multiple PDFs → Move QR → Crop → Trim → Merge & Download")

# -------------------------- SIDEBAR --------------------------
with st.sidebar:
    st.header("QR Settings")
    LEFT_INCHES = st.number_input("QR Left (inches)", min_value=0.0, value=2.5, step=0.1)
    TOP_INCHES = st.number_input("QR Top (inches)", min_value=0.0, value=0.5, step=0.1)
    SCALE_FACTOR = st.slider("QR Scale", 1.0, 3.0, 1.25, 0.05)

    st.header("Crop Settings")
    CROP_LEFT_INCHES = st.number_input("Crop: Keep from left (inches)", value=3.5, step=0.1)
    TRIM_FROM_BOTTOM_INCHES = st.number_input("Trim from Bottom (inches)", value=1.0, step=0.1)
    DPI_RENDER = st.selectbox("Detection DPI", [200, 300], index=0)

# Conversions
left_pt = LEFT_INCHES * 72
top_pt = TOP_INCHES * 72
crop_left_pt = CROP_LEFT_INCHES * 72
trim_bottom_pt = TRIM_FROM_BOTTOM_INCHES * 72

# -------------------------- SAFE INSERT --------------------------
def safe_insert(page, rect, stream=None, pixmap=None):
    if rect.is_empty or rect.width <= 0 or rect.height <= 0:
        return False
    try:
        if stream:
            page.insert_image(rect, stream=stream)
        elif pixmap:
            page.insert_image(rect, pixmap=pixmap)
        return True
    except:
        return False

# -------------------------- MULTI-PDF UPLOAD --------------------------
uploaded_files = st.file_uploader(
    "Drag & drop multiple PDFs here",
    type="pdf",
    accept_multiple_files=True,   # THIS IS THE KEY
    help="Hold Ctrl (or Cmd) to select multiple, or drag-and-drop"
)

if not uploaded_files:
    st.info("Upload one or more PDFs to begin.")
    st.stop()

# Sort by name
uploaded_files = sorted(uploaded_files, key=lambda x: x.name)

st.success(f"Uploaded **{len(uploaded_files)} PDF(s)**: {', '.join([f.name for f in uploaded_files[:5]])}{'...' if len(uploaded_files)>5 else ''}")

# -------------------------- PROCESS --------------------------
if st.button("Process & Merge All", type="primary"):
    merged_doc = fitz.open()
    progress_bar = st.progress(0)
    status_text = st.empty()
    total_qr_moved = 0
    detector = cv2.QRCodeDetector()
    total_pages = sum(len(fitz.open(stream=uf.getvalue())) for uf in uploaded_files)
    processed = 0

    temp_doc = fitz.open()

    for file_idx, uploaded_file in enumerate(uploaded_files):
        doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
        pages_in_file = len(doc)

        for pno in range(pages_in_file):
            src_page = doc[pno]
            w0, h0 = src_page.rect.width, src_page.rect.height

            # Final size
            final_h = max(h0 - trim_bottom_pt, 100)
            crop_rect = fitz.Rect(0, 0, crop_left_pt, final_h)
            final_w = crop_rect.width

            # Temp full-size page
            temp_doc.new_page(width=w0, height=h0)
            tmp_page = temp_doc[0]
            tmp_page.show_pdf_page(tmp_page.rect, doc, pno)

            found = False

            # --- A. Embedded images ---
            for img in src_page.get_images(full=True):
                xref = img[0]
                bbox = src_page.get_image_bbox(img)
                if bbox.is_empty or bbox.width < 30 or bbox.height < 30:
                    continue

                img_data = doc.extract_image(xref)["image"]
                arr = np.frombuffer(img_data, np.uint8)
                cv_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if cv_img is None:
                    continue

                ok, _, _ = detector.detectAndDecode(cv_img)
                if ok:
                    tmp_page.draw_rect(bbox, fill=(1, 1, 1))
                    nw = bbox.width * SCALE_FACTOR
                    nh = bbox.height * SCALE_FACTOR
                    nx = left_pt
                    ny = top_pt
                    new_rect = fitz.Rect(nx, ny, nx + nw, ny + nh)
                    if safe_insert(tmp_page, new_rect, stream=img_data):
                        found = True
                        total_qr_moved += 1
                    break

            # --- B. Fallback render ---
            if not found:
                try:
                    mat = fitz.Matrix(DPI_RENDER / 72, DPI_RENDER / 72)
                    pix = src_page.get_pixmap(matrix=mat)
                    arr = np.frombuffer(pix.tobytes("png"), np.uint8)
                    cv_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if cv_img is None:
                        raise

                    ok, _, pts = detector.detectAndDecode(cv_img)
                    if ok and pts is not None:
                        pts = pts[0]
                        scale = 72 / DPI_RENDER
                        xs = pts[:, 0] * scale
                        ys = pts[:, 1] * scale
                        bbox = fitz.Rect(xs.min(), ys.min(), xs.max(), ys.max())
                        tmp_page.draw_rect(bbox, fill=(1, 1, 1))

                        nw = bbox.width * SCALE_FACTOR
                        nh = bbox.height * SCALE_FACTOR
                        nx = left_pt
                        ny = top_pt
                        new_rect = fitz.Rect(nx, ny, nx + nw, ny + nh)

                        clip_q = fitz.Rect(xs.min(), ys.min(), xs.max(), ys.max())
                        qr_pix = src_page.get_pixmap(matrix=mat, clip=clip_q)
                        if safe_insert(tmp_page, new_rect, pixmap=qr_pix):
                            found = True
                            total_qr_moved += 1
                except:
                    pass

            # Add to merged
            final_page = merged_doc.new_page(width=final_w, height=final_h)
            final_page.show_pdf_page(final_page.rect, temp_doc, 0, clip=crop_rect)

            processed += 1
            progress_bar.progress(processed / total_pages)
            status_text.text(f"{uploaded_file.name} | Page {pno+1}/{pages_in_file}")

            # Reset temp_doc
            temp_doc.close()
            temp_doc = fitz.open()

        doc.close()

    temp_doc.close()

    # --- SAVE ---
    output = BytesIO()
    merged_doc.save(output, garbage=4, deflate=True, clean=True)
    merged_doc.close()
    output.seek(0)

    st.success(f"Done! Processed {len(uploaded_files)} file(s) | QR moved: {total_qr_moved}")
    st.download_button(
        "Download Merged PDF",
        output,
        "MERGED_QR_CROPPED.pdf",
        "application/pdf"
    )
    st.balloons()