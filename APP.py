"""
================================================================================
COMPLETE INTEGRATED ID BADGE & BARCODE GENERATOR (STREAMLIT APP)
================================================================================
"""

from datetime import datetime
import io
import os
import base64
import barcode
from barcode.writer import ImageWriter
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from psd_tools import PSDImage
from rembg import new_session, remove
import streamlit as st

# Page Configuration (Must be first Streamlit command)
st.set_page_config(page_title="Integrated ID & Barcode Generator", layout="wide")


# ==============================================================================
# --- CACHED REMBG ONNX SESSION & FONT LOADER ---
# ==============================================================================
def get_onnx_providers() -> list[str]:
    available = ort.get_available_providers()
    preferred = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [p for p in preferred if p in available]
    return selected or ["CPUExecutionProvider"]


@st.cache_resource(show_spinner="Loading rembg ONNX model session...")
def load_rembg_session(model_name: str = "u2net_human_seg"):
    return new_session(model_name=model_name, providers=get_onnx_providers())


def load_arial_font(font_size: int):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "arial.ttf"),
        os.path.join(base_dir, "ARIAL.TTF"),
        "arial.ttf",
        "ARIAL.TTF",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


# ==============================================================================
# --- LOCAL BACKGROUND IMAGE CSS INJECTION ---
# ==============================================================================
bg_image_path = "backround.png"
if os.path.exists(bg_image_path):
    with open(bg_image_path, "rb") as img_file:
        encoded_bg = base64.b64encode(img_file.read()).decode()

    page_bg_css = f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background-image: url("data:image/png;base64,{encoded_bg}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    [data-testid="stMainBlockContainer"] {{
        background-color: rgba(20, 20, 25, 0.82);
        border-radius: 15px;
        padding: 2rem;
    }}
    h1, h2, h3, p, label, .stMarkdown, li {{
        color: white !important;
    }}
    </style>
    """
    st.markdown(page_bg_css, unsafe_allow_html=True)

# Initialize Session State
if "step" not in st.session_state:
    st.session_state.step = 1
if "processed_cutout" not in st.session_state:
    st.session_state.processed_cutout = None
if "last_uploaded_key" not in st.session_state:
    st.session_state.last_uploaded_key = None
if "front_badge_data" not in st.session_state:
    st.session_state.front_badge_data = {}

# ==========================================
# PAGE 1: PHOTO UPLOAD, BG REMOVAL & SLIDER PLACEMENT
# ==========================================
if st.session_state.step == 1:
    st.title("📸 Step 1: Upload Photo, Remove Background & Adjust Placement")
    st.markdown(
        "Upload your employee selfie. Background removal runs via cached ONNX session once per uploaded file, and you can fine-tune placement instantly."
    )

    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        uploaded_file = st.file_uploader(
            "Upload Smartphone Selfie / Photo", type=["jpg", "jpeg", "png"]
        )
    with col_up2:
        model_choice = st.selectbox(
            "ONNX Segmentation Model",
            ["u2net_human_seg", "isnet-general-use", "u2net"],
            index=0,
        )
        st.caption(f"ONNX Providers: {', '.join(get_onnx_providers())}")

    rembg_session = load_rembg_session(model_choice)

    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}:{uploaded_file.size}:{model_choice}"
        if st.session_state.last_uploaded_key != file_key:
            with st.spinner(
                f"Removing background locally using ONNX ({model_choice})..."
            ):
                input_image = Image.open(uploaded_file)
                selfie_img = ImageOps.exif_transpose(input_image).convert("RGBA")
                st.session_state.processed_cutout = remove(
                    selfie_img, session=rembg_session
                )
                st.session_state.last_uploaded_key = file_key

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🎛️ Placement & Sizing Sliders")
        st.session_state.photo_y_offset = st.slider(
            "Main Photo Y Offset", -300, 500, 100, 5
        )
        st.session_state.size_multiplier = st.slider(
            "Main Photo Scale Multiplier", 0.5, 2.0, 1.0, 0.05
        )
        st.session_state.x_offset_nudge = st.slider(
            "Main Photo X Nudge", -300, 300, 20, 5
        )

        st.markdown("---")
        st.session_state.ghost_opacity = st.slider(
            "Ghost Watermark Opacity", 0.0, 1.0, 0.60, 0.05
        )
        st.session_state.ghost_scale = st.slider(
            "Ghost Scale", 0.1, 1.0, 0.40, 0.02
        )
        st.session_state.ghost_x_offset = st.slider(
            "Ghost X Offset", 0, 3000, 2075, 10
        )
        st.session_state.ghost_y_offset = st.slider(
            "Ghost Y Offset", -1000, 1000, -175, 10
        )

    with col2:
        st.subheader("✨ Live Placement Preview")
        if st.session_state.processed_cutout is not None:
            if os.path.exists("FRONT.psd") and os.path.exists("bg_front.png"):
                psd = PSDImage.open("FRONT.psd")
                preview_img = Image.open("bg_front.png").convert("RGBA")

                max_size_box = (147, 443, 1356, 2031)
                preferred_box = (-16, 533, 1331, 2297)
                ghost_target_box = None

                for layer in psd.descendants():
                    if layer.name == "PHOTO_MAX_SIZE" and layer.bbox != (
                        0,
                        0,
                        0,
                        0,
                    ):
                        max_size_box = layer.bbox
                    elif layer.name == "PHOT_HEADSHOT" and layer.bbox != (
                        0,
                        0,
                        0,
                        0,
                    ):
                        preferred_box = layer.bbox
                    elif layer.name == "DBB_PHOTO" and layer.bbox != (
                        0,
                        0,
                        0,
                        0,
                    ):
                        ghost_target_box = layer.bbox

                cutout = st.session_state.processed_cutout.copy()

                # Ghost Watermark
                r, g, b, a = cutout.split()
                grey_cutout = cutout.convert("L").convert("RGBA")
                grey_cutout.putalpha(a)

                ghost_w = int(cutout.width * st.session_state.ghost_scale)
                ghost_h = int(cutout.height * st.session_state.ghost_scale)
                grey_cutout.thumbnail(
                    (ghost_w, ghost_h), Image.Resampling.LANCZOS
                )

                alpha_channel_ghost = grey_cutout.split()[3].point(
                    lambda p: int(p * st.session_state.ghost_opacity)
                )
                grey_cutout.putalpha(alpha_channel_ghost)

                if ghost_target_box:
                    gx1, gy1, _, _ = ghost_target_box
                    ghost_x = gx1 - 20 + st.session_state.ghost_x_offset
                    ghost_y = gy1 - 100 + st.session_state.ghost_y_offset
                else:
                    ghost_x = 1250 + st.session_state.ghost_x_offset
                    ghost_y = 1300 + st.session_state.ghost_y_offset

                preview_img.paste(
                    grey_cutout, (ghost_x, ghost_y), grey_cutout
                )

                # Main Headshot
                target_x1, _, target_x2, _ = preferred_box
                target_width = target_x2 - target_x1
                target_height = preferred_box[3] - preferred_box[1]
                box_w = int(target_width * st.session_state.size_multiplier)
                box_h = int(target_height * st.session_state.size_multiplier)

                cutout.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)

                shadow_alpha = cutout.split()[3]
                shadow = Image.new("RGBA", cutout.size, (0, 0, 0, 0))
                shadow.paste((0, 0, 0, 110), (0, 0), shadow_alpha)
                shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))

                paste_x = (
                    target_x1
                    + (target_width - cutout.width) // 2
                    + st.session_state.x_offset_nudge
                )
                paste_y = max_size_box[1] + st.session_state.photo_y_offset

                preview_img.paste(shadow, (paste_x - 3, paste_y + 4), shadow)
                preview_img.paste(cutout, (paste_x, paste_y), cutout)

                preview_img.thumbnail((700, 950))
                st.image(
                    preview_img,
                    caption="Live Placement Preview",
                    use_container_width=True,
                )
            else:
                st.warning(
                    "Missing `FRONT.psd` or `bg_front.png` in directory."
                )
        else:
            st.info(
                "Upload a photo to see background removal and live placement preview."
            )

    st.markdown("---")
    if st.button(
        "Next: Edit Front Text Fields ➡️",
        type="primary",
        disabled=(st.session_state.processed_cutout is None),
    ):
        st.session_state.step = 2
        st.rerun()


# ==========================================
# PAGE 2: FRONT TEXT FIELD EDITOR & EXPORT
# ==========================================
elif st.session_state.step == 2:
    st.title("📝 Step 2: Edit Front Badge Text Fields")
    st.markdown(
        "Fill out front details matching exact AAMVA layer elements. Height converts to feet/inches, weight appends 'lb', and MINI1-3 calculate automatically."
    )

    if st.button("⬅️ Back to Photo Adjustment"):
        st.session_state.step = 1
        st.rerun()

    st.markdown("---")
    col_form, col_preview = st.columns([1, 1])

    with col_form:
        st.subheader("Front Badge Data Inputs")
        daq = st.text_input("DAQ (Customer ID Number)", "T8717669", key="f_daq")
        dba = st.text_input(
            "DBA (Expiration Date MMDDYYYY)", "02012027", key="f_dba"
        )
        dcs = st.text_input("DCS (Last Name)", "QUACH", key="f_dcs")
        dac = st.text_input("DAC (First Name)", "LAURENCE", key="f_dac")
        dde = st.text_input("DDE (Last Name Truncation)", "N", key="f_dde")
        dad = st.text_input("DAD (Middle Name)", "NONE", key="f_dad")
        ddf = st.text_input("DDF (First Name Truncation)", "U", key="f_ddf")
        ddg = st.text_input("DDG (Middle Name Truncation)", "U", key="f_ddg")
        dag = st.text_input(
            "DAG (Street Address)", "4831 PORTOLA CT", key="f_dag"
        )
        dai = st.text_input("DAI (City)", "CARLSBAD", key="f_dai")
        daj = st.text_input("DAJ (State)", "CA", key="f_daj")
        dak = st.text_input("DAK (ZIP Code)", "92010", key="f_dak")
        dbb = st.text_input(
            "DBB (Date of Birth MMDDYYYY)", "02011974", key="f_dbb"
        )
        dbc = st.text_input("DBC (Sex Code 1=M, 2=F)", "1", key="f_dbc")
        dau = st.text_input("DAU (Height e.g. 070 IN)", "070 IN", key="f_dau")
        daz = st.text_input("DAZ (Hair Color)", "BRO", key="f_daz")
        daw = st.text_input("DAW (Weight lbs)", "147", key="f_daw")
        day = st.text_input("DAY (Eye Color)", "BRO", key="f_day")
        dbd = st.text_input(
            "DBD (Issue Date MMDDYYYY)", "10102022", key="f_dbd"
        )
        dcf = st.text_input(
            "DCF (Document Discriminator)",
            "10/10/202237710/CCFD/27",
            key="f_dcf",
        )

        # Automatic calculation for MINI layers (First initial, Last initial, 2-digit birth year)
        try:
            m1 = dac.strip()[:1].upper()
            m2 = dcs.strip()[:1].upper()
            m3 = dbb.strip()[-2:] if len(dbb.strip()) >= 8 else "74"
        except Exception:
            m1, m2, m3 = "L", "Q", "74"

        st.session_state.front_badge_data = {
            "DAQ": daq,
            "DBA": dba,
            "DCS": dcs,
            "DAC": dac,
            "DDE": dde,
            "DAD": dad,
            "DDF": ddf,
            "DDG": ddg,
            "DAG": dag,
            "DAI": dai,
            "DAJ": daj,
            "DAK": dak,
            "DBB": dbb,
            "DBC": dbc,
            "DAU": dau,
            "DAZ": daz,
            "DAW": daw,
            "DAY": day,
            "DBD": dbd,
            "DCF": dcf,
            "DBB_FRONT_SECONDARY": dbb,
            "DBB_PHOTO": dbb[-6:],
            "MINI1": m1,
            "MINI2": m2,
            "MINI3": m3,
        }

    with col_preview:
        st.subheader("✨ Front Badge Output")
        if st.button("Generate Front Badge", type="primary"):
            with st.spinner("Rendering front badge..."):
                psd_path = "FRONT.psd"
                background_path = "bg_front.png"
                output_path = "final_badge_front.png"

                if os.path.exists(psd_path) and os.path.exists(background_path):
                    psd = PSDImage.open(psd_path)
                    img = Image.open(background_path).convert("RGBA")

                    max_size_box = (147, 443, 1356, 2031)
                    preferred_box = (-16, 533, 1331, 2297)
                    ghost_target_box = None

                    for layer in psd.descendants():
                        if layer.name == "PHOTO_MAX_SIZE" and layer.bbox != (
                            0,
                            0,
                            0,
                            0,
                        ):
                            max_size_box = layer.bbox
                        elif layer.name == "PHOT_HEADSHOT" and layer.bbox != (
                            0,
                            0,
                            0,
                            0,
                        ):
                            preferred_box = layer.bbox
                        elif layer.name == "DBB_PHOTO" and layer.bbox != (
                            0,
                            0,
                            0,
                            0,
                        ):
                            ghost_target_box = layer.bbox

                    cutout = st.session_state.processed_cutout.copy()

                    # Ghost Watermark
                    r, g, b, a = cutout.split()
                    grey_cutout = cutout.convert("L").convert("RGBA")
                    grey_cutout.putalpha(a)
                    ghost_w = int(cutout.width * st.session_state.ghost_scale)
                    ghost_h = int(cutout.height * st.session_state.ghost_scale)
                    grey_cutout.thumbnail(
                        (ghost_w, ghost_h), Image.Resampling.LANCZOS
                    )
                    alpha_channel_ghost = grey_cutout.split()[3].point(
                        lambda p: int(p * st.session_state.ghost_opacity)
                    )
                    grey_cutout.putalpha(alpha_channel_ghost)

                    if ghost_target_box:
                        gx1, gy1, _, _ = ghost_target_box
                        ghost_x = gx1 - 20 + st.session_state.ghost_x_offset
                        ghost_y = gy1 - 100 + st.session_state.ghost_y_offset
                    else:
                        ghost_x = 1250 + st.session_state.ghost_x_offset
                        ghost_y = 1300 + st.session_state.ghost_y_offset
                    img.paste(grey_cutout, (ghost_x, ghost_y), grey_cutout)

                    # Main Headshot
                    target_x1, _, target_x2, _ = preferred_box
                    target_width = target_x2 - target_x1
                    target_height = preferred_box[3] - preferred_box[1]
                    box_w = int(target_width * st.session_state.size_multiplier)
                    box_h = int(
                        target_height * st.session_state.size_multiplier
                    )
                    cutout.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)

                    shadow_alpha = cutout.split()[3]
                    shadow = Image.new("RGBA", cutout.size, (0, 0, 0, 0))
                    shadow.paste((0, 0, 0, 110), (0, 0), shadow_alpha)
                    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))

                    paste_x = (
                        target_x1
                        + (target_width - cutout.width) // 2
                        + st.session_state.x_offset_nudge
                    )
                    paste_y = max_size_box[1] + st.session_state.photo_y_offset
                    img.paste(shadow, (paste_x - 3, paste_y + 4), shadow)
                    img.paste(cutout, (paste_x, paste_y), cutout)

                    # Text Fields (Combined DAI, DAJ, DAK, Slashed Dates, M/F Sex, Height/Weight Formatting, Safety Checks)
                    draw = ImageDraw.Draw(img)
                    y_offset = -12
                    red_fields = {"DAQ", "DBA", "DBB"}
                    city = st.session_state.front_badge_data.get(
                        "DAI", ""
                    ).strip()
                    state = st.session_state.front_badge_data.get(
                        "DAJ", ""
                    ).strip()
                    zip_code = st.session_state.front_badge_data.get(
                        "DAK", ""
                    ).strip()
                    combined_location = f"{city}, {state} {zip_code}".strip()

                    for layer in psd.descendants():
                        if layer.is_group() or layer.kind != "type":
                            continue
                        if layer.name in st.session_state.front_badge_data:
                            x1, y1, x2, y2 = layer.bbox

                            # SAFETY CHECK: Skip layers with (0,0,0,0) or internal helper layers
                            if (x1, y1, x2, y2) == (
                                0,
                                0,
                                0,
                                0,
                            ) or layer.name in {
                                "DBB_PHOTO",
                                "DBB_FRONT_SECONDARY",
                            }:
                                continue

                            try:
                                style_run = layer.engine_dict["StyleRun"][
                                    "RunArray"
                                ][0]["StyleSheet"]["StyleSheetData"]
                                font_size = round(
                                    style_run.get("FontSize", 24)
                                )
                            except (KeyError, IndexError, TypeError):
                                font_size = 100
                            font = load_arial_font(font_size)

                            if layer.name in {"DAI", "DAJ", "DAK"}:
                                if layer.name == "DAI":
                                    draw.text(
                                        (x1, y1 + y_offset),
                                        combined_location,
                                        font=font,
                                        fill=(25, 25, 25),
                                    )
                                continue
                            else:
                                raw_value = str(
                                    st.session_state.front_badge_data[
                                        layer.name
                                    ]
                                )
                                text_value = raw_value

                                # Format dates with slashes (MM/DD/YYYY)
                                if (
                                    layer.name in {"DBB", "DBA", "DBD"}
                                    and len(raw_value) == 8
                                    and raw_value.isdigit()
                                ):
                                    text_value = f"{raw_value[:2]}/{raw_value[2:4]}/{raw_value[4:]}"

                                # Convert numeric sex code (1/2) to human-readable (M/F)
                                elif layer.name == "DBC":
                                    if raw_value == "1":
                                        text_value = "M"
                                    elif raw_value == "2":
                                        text_value = "F"

                                # Convert height total inches (e.g., "070 IN") into feet & inches (e.g., "5' 10\"")
                                elif layer.name == "DAU":
                                    try:
                                        digits = "".join(
                                            filter(str.isdigit, raw_value)
                                        )
                                        if digits:
                                            total_inches = int(digits)
                                            feet = total_inches // 12
                                            inches = total_inches % 12
                                            text_value = f"{feet}' {inches}\""
                                    except Exception:
                                        pass

                                # Append 'lb' to weight on front human-readable display
                                elif layer.name == "DAW":
                                    clean_weight = "".join(
                                        filter(str.isdigit, raw_value)
                                    )
                                    if clean_weight:
                                        text_value = f"{clean_weight} lb"

                                rgb = (
                                    (195, 114, 51)
                                    if layer.name in red_fields
                                    else (25, 25, 25)
                                )
                                draw.text(
                                    (x1, y1 + y_offset),
                                    text_value,
                                    font=font,
                                    fill=rgb,
                                )

                    img.save(output_path)
                    st.success("Front Badge Generated Successfully!")
                    st.image(
                        output_path,
                        caption="Completed Front Badge",
                        use_container_width=True,
                    )
                    with open(output_path, "rb") as file:
                        st.download_button(
                            "📥 Download Front Badge",
                            file,
                            "final_badge_front.png",
                            "image/png",
                        )
                else:
                    st.error(
                        "Missing `FRONT.psd` or `bg_front.png` in directory."
                    )

    st.markdown("---")
    if st.button("Next: Edit Back ID & Barcodes ➡️", type="primary"):
        st.session_state.step = 3
        st.rerun()


# ==========================================
# PAGE 3: BACK ID, BARCODES & EXPORT
# ==========================================
elif st.session_state.step == 3:
    st.title("🔙 Step 3: Edit Back ID, Barcodes & Position Sliders")
    st.markdown(
        "Configure back layers (`DCK`, `DDB`, `DBB_BACK_SHORT`), transparent textless Code 128, and AAMVA PDF417 matrix generation."
    )

    if st.button("⬅️ Back to Front Badge"):
        st.session_state.step = 2
        st.rerun()

    def get_day_of_year(date_str):
        try:
            clean = date_str.strip()
            dt = datetime.strptime(clean, "%m%d%Y")
            return dt.strftime("%y"), dt.strftime("%j").zfill(3)
        except Exception:
            return "22", "283"

    # --- Fixed AAMVA Payload Builder ---
    def build_aamva_payload(data_dict):
        CR = "\r"
        LF = "\n"
        RS = "\x1e"

        elements = []

        def add(code, val):
            if val is not None and str(val).strip() != "":
                elements.append(f"{code}{str(val).strip()}")

        add("DAQ", data_dict.get("DAQ", ""))
        add("DCS", data_dict.get("DCS", ""))
        add("DDE", data_dict.get("DDE", "N"))
        add("DAC", data_dict.get("DAC", ""))
        add("DDF", data_dict.get("DDF", "U"))
        add("DAD", data_dict.get("DAD", "NONE"))
        add("DDG", data_dict.get("DDG", "U"))
        elements.append("DCAC")
        elements.append("DCBNONE")
        elements.append("DCDNONE")
        add("DBD", data_dict.get("DBD", ""))
        add("DBB", data_dict.get("DBB", ""))
        add("DBA", data_dict.get("DBA", ""))
        add("DBC", data_dict.get("DBC", "1"))
        add("DAU", data_dict.get("DAU", ""))
        add("DAY", data_dict.get("DAY", ""))
        add("DAG", data_dict.get("DAG", ""))
        add("DAI", data_dict.get("DAI", ""))
        add("DAJ", data_dict.get("DAJ", "CA"))

        raw_zip = "".join(
            filter(str.isdigit, str(data_dict.get("DAK", "92010")))
        )
        padded_zip = raw_zip.ljust(9, "0")[:9] + "  "
        elements.append(f"DAK{padded_zip}")

        add("DCF", data_dict.get("DCF", ""))
        add("DCG", "USA")

        if data_dict.get("DAW"):
            add("DAW", data_dict.get("DAW", ""))
        if data_dict.get("DAZ"):
            add("DAZ", data_dict.get("DAZ", ""))

        add("DCK", data_dict.get("DCK", ""))
        add("DDA", "F")
        add("DDB", data_dict.get("DDB", ""))

        dl_body = "DL" + "".join([elem + CR for elem in elements])
        jurisdiction_trailer = f"ZCZCABRN{CR}ZCBBRN{CR}ZCC{CR}ZCD{CR}"

        iin = "636014"
        aamva_version = "09"
        jurisdiction_version = "01"
        entry_count = "02"

        dummy_header = f"@{LF}{RS}{CR}ANSI {iin}{aamva_version}{jurisdiction_version}{entry_count}DL00000000ZC00000000"
        header_base_len = len(dummy_header)

        dl_start_offset = header_base_len
        dl_subfile_len = len(dl_body)
        zc_start_offset = dl_start_offset + dl_subfile_len
        zc_subfile_len = len(jurisdiction_trailer)

        header = f"@{LF}{RS}{CR}ANSI {iin}{aamva_version}{jurisdiction_version}{entry_count}DL{dl_start_offset:04d}{dl_subfile_len:04d}ZC{zc_start_offset:04d}{zc_subfile_len:04d}"

        return header + dl_body + jurisdiction_trailer

    col_back_form, col_back_preview = st.columns([1, 1])

    with col_back_form:
        st.subheader("Back Metadata Inputs")

        front_data = st.session_state.get("front_badge_data", {})
        default_dbd = front_data.get("DBD", "10102022")
        default_daq = front_data.get("DAQ", "T8717669")

        yy_str, doy_str = get_day_of_year(default_dbd)
        auto_calculated_dck = f"{yy_str}{doy_str}{default_daq}0401"

        dck = st.text_input(
            "DCK (Inventory / Control Number)", auto_calculated_dck, key="b_dck"
        )
        ddb = st.text_input("DDB (Revision Date)", "10102022", key="b_ddb")

        raw_dbb = front_data.get("DBB", "11281978")
        try:
            dt_dob = datetime.strptime(raw_dbb.strip(), "%m%d%Y")
            default_short_dob = dt_dob.strftime("%m%d%y")
        except Exception:
            default_short_dob = "112878"

        dbb_back_short_val = st.text_input(
            "DBB Back Short (MMDDYY)", default_short_dob, key="b_dbb_short"
        )

        st.markdown("---")
        st.subheader("📊 Barcode Positioning & Sizing Sliders")

        # PDF417 Independent X and Y Controls (Defaults: Width 3.05, Height 1.00, X 100, Y 752)
        st.markdown("**PDF417 Matrix Controls (Independent X/Y Scaling)**")
        pdf_width_scale = st.slider(
            "PDF417 Width (X-Axis Stretch)", 0.5, 5.0, 3.05, 0.05, key="pdf_w_scale"
        )
        pdf_height_scale = st.slider(
            "PDF417 Height (Y-Axis Scale)", 0.2, 3.0, 1.00, 0.05, key="pdf_h_scale"
        )
        pdf_x = st.slider("PDF417 X Position", 0, 2000, 100, 10, key="pdf_x")
        pdf_y = st.slider("PDF417 Y Position", 0, 2000, 752, 10, key="pdf_y")

        # Code 128 Independent X and Y Controls (Defaults: Width 0.60, Height 0.55, X 590, Y 0)
        st.markdown("**Code 128 Barcode Controls (No Text, Transparent)**")
        c128_width_scale = st.slider(
            "Code 128 Width (X-Axis Stretch)",
            0.5,
            5.0,
            0.60,
            0.05,
            key="c128_w_scale",
        )
        c128_height_scale = st.slider(
            "Code 128 Height (Y-Axis Scale)",
            0.2,
            3.0,
            0.55,
            0.05,
            key="c128_h_scale",
        )
        c128_x = st.slider("Code 128 X Position", 0, 2000, 590, 10, key="c128_x")
        c128_y = st.slider("Code 128 Y Position", 0, 2000, 0, 10, key="c128_y")

        back_badge_data = {
            "DCK": dck,
            "DDB": ddb,
            "DBB_BACK_SHORT": dbb_back_short_val,
        }

        full_payload_data = {**front_data, **back_badge_data}
        aamva_payload_str = build_aamva_payload(full_payload_data)

        with st.expander("🔍 Inspect Generated AAMVA Raw Payload"):
            st.code(aamva_payload_str.replace("\r", "\n"), language="text")

    with col_back_preview:
        st.subheader("✨ Back ID & Barcode Output")
        if st.button("Generate Back Badge & Barcodes", type="primary"):
            with st.spinner(
                "Rendering back badge, building AAMVA payload, and generating barcodes..."
            ):
                psd_back_path = "BACK.psd"
                background_back_path = "bg_back.png"
                output_back_path = "final_badge_back.png"

                if os.path.exists(psd_back_path) and os.path.exists(
                    background_back_path
                ):
                    psd_b = PSDImage.open(psd_back_path)
                    img_b = Image.open(background_back_path).convert("RGBA")
                    draw_b = ImageDraw.Draw(img_b)
                    img_w, img_h = img_b.size

                    # 1. Write Back Text Fields
                    for layer in psd_b.descendants():
                        if layer.is_group() or layer.kind != "type":
                            continue

                        if layer.name in back_badge_data:
                            x1, y1, x2, y2 = layer.bbox

                            if (x1, y1, x2, y2) == (0, 0, 0, 0):
                                continue

                            try:
                                style_run = layer.engine_dict["StyleRun"][
                                    "RunArray"
                                ][0]["StyleSheet"]["StyleSheetData"]
                                font_size = round(
                                    style_run.get("FontSize", 28)
                                )
                            except (KeyError, IndexError, TypeError):
                                font_size = 28

                            font_size = min(max(font_size, 24), 40)
                            font = load_arial_font(font_size)

                            if layer.name == "DBB_BACK_SHORT":
                                val = str(back_badge_data[layer.name])
                                txt_img = Image.new(
                                    "RGBA", (220, 60), (255, 255, 255, 0)
                                )
                                txt_draw = ImageDraw.Draw(txt_img)
                                txt_draw.text(
                                    (0, 0), val, font=font, fill=(25, 25, 25)
                                )

                                rotated_txt = txt_img.rotate(90, expand=True)
                                higher_y = max(0, y1 - 40)
                                img_b.paste(
                                    rotated_txt, (x1, higher_y), rotated_txt
                                )

                            elif layer.name == "DDB":
                                val = str(back_badge_data[layer.name])
                                bbox_text = draw_b.textbbox(
                                    (0, 0), val, font=font
                                )
                                text_w = bbox_text[2] - bbox_text[0]
                                text_h = bbox_text[3] - bbox_text[1]

                                corner_x = img_w - text_w - 50
                                corner_y = img_h - text_h - 40
                                draw_b.text(
                                    (corner_x, corner_y),
                                    val,
                                    font=font,
                                    fill=(25, 25, 25),
                                )

                            else:
                                draw_b.text(
                                    (x1, y1),
                                    str(back_badge_data[layer.name]),
                                    font=font,
                                    fill=(25, 25, 25),
                                )

                    # 2. Generate Code 128 Barcode (Textless, Transparent)
                    try:
                        rv = io.BytesIO()
                        code128_class = barcode.get_barcode_class("code128")
                        c128_obj = code128_class(
                            str(back_badge_data["DCK"]), writer=ImageWriter()
                        )
                        c128_obj.write(
                            rv,
                            options={
                                "module_height": 15.0,
                                "module_width": 1.0,
                                "font_size": 0,
                                "quiet_zone": 2,
                            },
                        )
                        rv.seek(0)

                        c128_img = Image.open(rv).convert("RGBA")
                        datas = c128_img.getdata()
                        newData = []
                        for item in datas:
                            if (
                                item[0] > 240
                                and item[1] > 240
                                and item[2] > 240
                            ):
                                newData.append((255, 255, 255, 0))
                            else:
                                newData.append(item)
                        c128_img.putdata(newData)

                        c128_w = int(c128_img.width * c128_width_scale)
                        c128_h = int(c128_img.height * c128_height_scale)
                        c128_img = c128_img.resize(
                            (c128_w, c128_h), Image.Resampling.LANCZOS
                        )
                        img_b.paste(c128_img, (c128_x, c128_y), c128_img)
                    except Exception as ex:
                        st.warning(f"Could not render Code 128 barcode: {ex}")

                    # 3. Generate AAMVA PDF417 Barcode using pdf417gen
                    try:
                        import pdf417gen

                        codes = pdf417gen.encode(
                            aamva_payload_str, security_level=5
                        )
                        pdf_img = pdf417gen.render_image(
                            codes, scale=2, ratio=3
                        ).convert("RGBA")

                        pdf_w = int(pdf_img.width * pdf_width_scale)
                        pdf_h = int(pdf_img.height * pdf_height_scale)
                        pdf_img = pdf_img.resize(
                            (pdf_w, pdf_h), Image.Resampling.LANCZOS
                        )

                        img_b.paste(pdf_img, (pdf_x, pdf_y), pdf_img)
                    except Exception as ex:
                        st.warning(f"Could not render PDF417 barcode: {ex}")
                        pdf_w = int(1157 * pdf_width_scale * 0.55)
                        pdf_h = int(335 * pdf_height_scale * 0.55)
                        pdf_box = Image.new(
                            "RGBA", (pdf_w, pdf_h), (20, 20, 20, 255)
                        )
                        img_b.paste(pdf_box, (pdf_x, pdf_y), pdf_box)

                    img_b.save(output_back_path)
                    st.success("Back Badge & Barcodes Generated Successfully!")
                    st.image(
                        output_back_path,
                        caption="Completed Back Badge",
                        use_container_width=True,
                    )
                    with open(output_back_path, "rb") as file:
                        st.download_button(
                            "📥 Download Back Badge",
                            file,
                            "final_badge_back.png",
                            "image/png",
                        )
                else:
                    st.error(
                        "Missing `BACK.psd` or `bg_back.png` template files in the directory."
                    )
