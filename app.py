"""Your app.    Run: streamlit run app.py"""
import hmac
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, heatmap, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")
RESULTS = Path("results")

TEAM = "Wissem Bahrouni"
SURE = 0.60                         # below this probability, the app says "not sure" and asks for a second photo
ADVICE = {                          # general advice: the rules change from one city to another
    "cardboard": "Flatten it and keep it dry, then put it with paper and cardboard.",
    "glass": "Empty it and put it in the glass container. No drinking glasses, no mirrors: they melt differently.",
    "metal": "Empty it, then put it with metal packaging. Metal can be recycled again and again.",
    "paper": "Keep it clean and dry, then put it with paper. Greasy paper cannot be recycled.",
    "plastic": "Empty it, then put it with plastic packaging. Check your local rules for bags and films.",
}

st.set_page_config(page_title="Smart Bin")


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


def read_photo(file):
    """Open a photo, put it upright, keep the centre square (the model was trained on squares)."""
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    side = min(512, *image.size)
    return ImageOps.fit(image, (side, side))


def ask_photo(label, key):
    source = st.radio(label, ["Upload", "Camera"], horizontal=True, key=f"{key}_source")
    if source == "Upload":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"], key=f"{key}_file")
    else:
        file = st.camera_input("Take a photo", key=f"{key}_camera")
    if file is None:
        return None
    try:
        return read_photo(file)
    except OSError:
        st.error("This file cannot be read as a photo. Try another one.")
        return None


def paint_heatmap(image, grid):
    """Colour in orange the zones that the model used."""
    mask = Image.fromarray((grid * 170).astype("uint8")).resize(image.size, Image.BICUBIC)
    return Image.composite(Image.new("RGB", image.size, (255, 110, 0)), image, mask)


def try_page(model):
    # TO_DO 6: "not sure" + second photo, sorting advice, and a heatmap that explains the answer.
    st.header("What is it made of?")
    st.caption("Put one object in the centre of the photo.")
    image = ask_photo("Photo", "first")
    if image is None:
        return
    images, probabilities = [image], predict(model, [image])[0]

    if probabilities.max() < SURE:
        st.warning(f"I am not sure: {probabilities.max():.0%} for {CLASSES[probabilities.argmax()]}. "
                   "Show me another side, or come closer: I will combine the two photos.")
        second = ask_photo("Second photo", "second")
        if second is not None:
            images.append(second)
            probabilities = predict(model, images).mean(dim=0)

    best = int(probabilities.argmax())
    sure = probabilities[best] >= SURE
    left, right = st.columns(2)
    for i, photo in enumerate(images, start=1):
        left.image(photo, caption=f"Photo {i}" if len(images) > 1 else None)
    right.metric(f"{probabilities[best]:.0%} sure", CLASSES[best].capitalize() if sure else f"Maybe {CLASSES[best]}")
    right.bar_chart(pd.Series(probabilities.tolist(), index=CLASSES), horizontal=True)
    if sure:
        right.success(ADVICE[CLASSES[best]])
    else:
        right.info("Still a doubt: check the recycling symbol on the object.")

    if st.toggle("Why this answer?"):
        st.caption(f"In orange: the zones that made the model think of {CLASSES[best]}. "
                   "Orange on the background means: do not trust this answer.")
        for column, photo in zip(st.columns(2), images):
            column.image(paint_heatmap(photo, heatmap(model, photo, best)))


def about_page():
    # TO_DO 7: our story. The tables come from results/, written by: python train.py --cv
    st.header("How we built it")
    st.write(f"By **{TEAM}**, for the course Deep Learning for Image Analysis.")
    st.markdown("""
**Our question.** The networks we start from learned to recognise *objects* on ImageNet. But a bottle can be glass or plastic:
we need the *material*. Is a material more a texture than an object?

**What we tested on MobileNet, one change at a time**
- **Augmentation** (zooms, flips, quarter turns, coloured lights like the ones in the photos): no clear effect alone.
- **Fine-tuning in three phases** (the new head, then the last layers, then everything, with smaller steps for the old layers):
  back to the level of our baseline, about 70%.
- **Texture head** (middle layers for textures + last layers for objects): about 3 points lower, so we dropped it.
  Our idea was reasonable, but the test did not support it on this network.
- **Several views** (the photo, a zoom, and their mirrors, then the average): about +1 point after fine-tuning, maybe luck.

**What we learned.** After fine-tuning, the training loss was almost zero but the validation accuracy stayed near 70%: the network
learned the training photos by heart. With 400 photos, this overfitting is our main limit.

**Our final network: EfficientNet-B2** (allowed by our professor). In cross-validation, going from MobileNet to EfficientNet-B0
raised the accuracy from 70% to 77%. On the leaderboard: MobileNet 68.6%, B0 79.6%, B2 80.2%.
The step from B0 to B2 is only about 3 photos, so it may be luck.

**How we compared.** 100 validation images are too few: 1 image is 1 point. So we cut the data into 5 parts and trained 5 times.
Each of the 500 images is predicted by a model that never saw it.
""")
    path = RESULTS / "experiments.csv"
    if not path.exists():
        st.info("The results will appear here after: python train.py --cv --name ...")
        return
    table = pd.read_csv(path)
    table["accuracy"] = table["accuracy_full"].where(table["views"] == "full", table["accuracy_multi"])
    st.subheader("Our experiments")
    st.dataframe(table[["name", "model", "head", "augment", "phases", "views", "accuracy", "spread"]], hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="percent") for c in ["accuracy", "spread"]})

    best = table.loc[table["accuracy"].idxmax(), "name"]
    path = RESULTS / f"{best}_predictions.csv"
    if not path.exists():
        return
    answers = pd.read_csv(path)
    st.subheader(f"What our best experiment ({best}) confuses")
    st.caption("Rows: the true material. Columns: the answer of the model. 100 images per row.")
    st.table(pd.crosstab(answers["true"], answers["predicted"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0))
    wrong = answers[answers["true"] != answers["predicted"]].nlargest(8, "confidence")
    if len(wrong):
        st.subheader("Its most confident mistakes")
    for i, (_, row) in enumerate(wrong.iterrows()):
        if i % 4 == 0:
            columns = st.columns(4)
        columns[i % 4].image(row["file"], caption=f"{row['true']}, not {row['predicted']} ({row['confidence']:.0%})")


# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("Smart Bin")
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Complete the TO_DOs, then run: python train.py")

try_tab, about_tab, submit_tab = st.tabs(["Try it", "About", "Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page()
with submit_tab:
    submit_page(model, version)
