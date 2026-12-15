import re
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

#konfigurasi halaman Streamlit
st.set_page_config(
    page_title="KLASTRA — Klasifikasi Cerita Rakyat Indonesia",
    page_icon="",
    layout="centered",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "lstm_model.pth"

# custom CSS untuk mempercantik tampilan
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Base Canvas */
html, body, .stApp {
    background-color: #F4F7FC !important;
    color: #0F172A !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.block-container {
    max-width: 720px !important;
    padding-top: 2.2rem !important;
    padding-bottom: 3.5rem !important;
}

header[data-testid="stHeader"] {background: transparent !important;}
footer {visibility: hidden !important;}
#MainMenu {visibility: hidden !important;}

/* --- HERO HEADER (MODERN NAVY BLUE) --- */
.hero-card {
    background: linear-gradient(135deg, #070F36 0%, #10216B 55%, #1A3399 100%);
    border-radius: 22px;
    padding: 32px 34px;
    color: #FFFFFF !important;
    margin-bottom: 22px;
    box-shadow: 0 16px 36px -8px rgba(10, 20, 69, 0.24);
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.hero-card::after {
    content: "";
    position: absolute;
    top: -60px;
    right: -60px;
    width: 210px;
    height: 210px;
    background: radial-gradient(circle, rgba(255,255,255,0.12) 0%, rgba(255,255,255,0) 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(6px);
    color: #E0E7FF !important;
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 14px;
    border-radius: 999px;
    margin-bottom: 14px;
    letter-spacing: 0.4px;
    border: 1px solid rgba(255, 255, 255, 0.2);
}
.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 34px !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
    margin: 0 0 6px 0 !important;
    color: #FFFFFF !important;
    line-height: 1.15 !important;
}
.hero-subtitle {
    font-size: 14.5px !important;
    color: #CBD5E1 !important;
    margin: 0 !important;
    font-weight: 400 !important;
}

/* --- MAIN INPUT CARD (CRISP WHITE) --- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border-radius: 22px !important;
    border: 1px solid #E2E8F0 !important;
    padding: 24px 26px !important;
    box-shadow: 0 10px 28px -6px rgba(15, 23, 42, 0.05) !important;
}

/* Pill Buttons (Contoh Cepat & Bersihkan) */
button[kind="secondary"] {
    border-radius: 10px !important;
    border: 1px solid #CBD5E1 !important;
    background-color: #F8FAFC !important;
    color: #0F1D5E !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    padding: 4px 12px !important;
    min-height: 34px !important;
    transition: all 0.18s ease !important;
}
button[kind="secondary"]:hover {
    border-color: #10216B !important;
    background-color: #10216B !important;
    color: #FFFFFF !important;
}

/* Popover Info Button */
div[data-testid="stPopover"] > button {
    border-radius: 10px !important;
    border: 1px solid #CBD5E1 !important;
    background-color: #F8FAFC !important;
    color: #10216B !important;
    min-height: 34px !important;
    padding: 2px 10px !important;
}
div[data-testid="stPopover"] > button:hover {
    border-color: #10216B !important;
    background-color: #EEF2FF !important;
}

/* Popover Body (Kotak Spesifikasi Model) */
div[data-testid="stPopoverBody"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 16px !important;
    padding: 18px 20px !important;
    box-shadow: 0 12px 28px -6px rgba(15, 23, 42, 0.14) !important;
}

div[data-testid="stPopoverBody"] p {
    color: #334155 !important;
    font-size: 13px !important;
    line-height: 1.7 !important;
}

div[data-testid="stPopoverBody"] strong {
    color: #0A1445 !important;
}

div[data-testid="stPopoverBody"] code {
    background-color: #EEF2FF !important;
    color: #10216B !important;
    border: 1px solid #C7D2FE !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
    font-size: 12px !important;
}


/* Text Area */
textarea {
    border-radius: 14px !important;
    border: 1.5px solid #CBD5E1 !important;
    background-color: #F8FAFC !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 14.5px !important;
    line-height: 1.65 !important;
    color: #0F172A !important;
    padding: 15px !important;
    transition: all 0.2s ease !important;
}
textarea::placeholder {
    color: #94A3B8 !important;
}
textarea:focus {
    border-color: #10216B !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 0 0 3px rgba(16, 33, 107, 0.12) !important;
}

/* Primary CTA Button */
button[kind="primary"] {
    background: linear-gradient(135deg, #0A1445 0%, #162A7C 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px 22px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    letter-spacing: 0.2px !important;
    box-shadow: 0 8px 20px -4px rgba(16, 33, 107, 0.28) !important;
    transition: all 0.2s ease !important;
}
button[kind="primary"]:hover {
    background: linear-gradient(135deg, #10216B 0%, #1E3A8A 100%) !important;
    transform: translateY(-1px);
    box-shadow: 0 10px 24px -4px rgba(16, 33, 107, 0.36) !important;
}

/* --- RESULT CARD (MODERN CLEAN) --- */
.result-card {
    background-color: #FFFFFF;
    border-radius: 22px;
    border: 1px solid #DCE4F2;
    border-top: 4px solid #10216B;
    padding: 28px 30px;
    margin-top: 22px;
    box-shadow: 0 12px 30px -8px rgba(15, 23, 42, 0.06);
}
.result-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
}
.result-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    color: #64748B;
    text-transform: uppercase;
}
.confidence-badge {
    font-size: 12px;
    background-color: #EEF2FF;
    color: #10216B;
    border: 1px solid #C7D2FE;
    padding: 4px 12px;
    border-radius: 999px;
    font-weight: 700;
}
.result-genre {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 32px !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
    color: #0A1445 !important;
    margin: 0 0 8px 0 !important;
    line-height: 1.2 !important;
}
.result-desc {
    font-size: 14px !important;
    color: #475569 !important;
    line-height: 1.6 !important;
    margin-bottom: 24px !important;
    padding-bottom: 18px;
    border-bottom: 1px solid #F1F5F9;
}
.prob-item {
    margin-bottom: 16px;
}
.prob-item:last-child {
    margin-bottom: 0;
}
.prob-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13.5px;
    margin-bottom: 6px;
}
.prob-name-active {
    font-weight: 700;
    color: #0A1445;
}
.prob-name-inactive {
    font-weight: 500;
    color: #64748B;
}
.prob-score-active {
    font-weight: 700;
    color: #10216B;
}
.prob-score-inactive {
    font-weight: 600;
    color: #94A3B8;
}
.prob-track {
    width: 100%;
    height: 9px;
    background-color: #EEF2F6;
    border-radius: 999px;
    overflow: hidden;
}
.prob-fill-active {
    height: 100%;
    background: linear-gradient(90deg, #0A1445 0%, #2541B2 100%);
    border-radius: 999px;
}
.prob-fill-inactive {
    height: 100%;
    background-color: #CBD5E1;
    border-radius: 999px;
}
</style>
""",
    unsafe_allow_html=True,
)


# arsitektur model LSTM untuk klasifikasi kalimat
class SentenceLSTM(nn.Module):

  def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.3):
    super().__init__()
    self.lstm = nn.LSTM(
        input_size=input_dim,
        hidden_size=hidden_dim,
        batch_first=True,
    )
    self.dropout = nn.Dropout(dropout)
    self.fc = nn.Linear(hidden_dim, num_classes)

  def forward(self, x):
    _, (h_n, _) = self.lstm(x)
    out = self.dropout(h_n[-1])
    return self.fc(out)


# fungsi untuk memuat pipeline klasifikasi cerita rakyat
@st.cache_resource
def load_klastra_pipeline(checkpoint_path):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  checkpoint = torch.load(
      checkpoint_path, map_location=device, weights_only=False
  )

  model_name = checkpoint.get("model_name", "indobenchmark/indobert-base-p1")
  input_dim = checkpoint["input_dim"]
  hidden_dim = checkpoint["hidden_dim"]
  num_classes = checkpoint["num_classes"]
  dropout = checkpoint["dropout"]
  max_tokens = checkpoint.get("max_tokens", 128)
  target_names = checkpoint.get("target_names", ["mitos", "legenda", "fabel"])

  tokenizer = AutoTokenizer.from_pretrained(model_name)
  indobert = AutoModel.from_pretrained(model_name).to(device)
  indobert.eval()

  lstm_model = SentenceLSTM(
      input_dim=input_dim,
      hidden_dim=hidden_dim,
      num_classes=num_classes,
      dropout=dropout,
  ).to(device)
  lstm_model.load_state_dict(checkpoint["lstm_state_dict"])
  lstm_model.eval()

  metadata = {
      "model_name": model_name,
      "input_dim": input_dim,
      "hidden_dim": hidden_dim,
      "num_classes": num_classes,
      "dropout": dropout,
      "learning_rate": checkpoint.get("learning_rate", "-"),
      "max_tokens": max_tokens,
      "target_names": target_names,
      "device": str(device),
  }
  return tokenizer, indobert, lstm_model, device, metadata


# fungsi untuk memisahkan teks menjadi kalimat-kalimat
def split_sentences(text):
  text = re.sub(r"\s+", " ", text).strip()
  if not text:
    return []
  return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


@torch.no_grad()
def predict_cerita(teks, tokenizer, indobert, lstm_model, device, metadata):
  sentences = split_sentences(teks)
  if not sentences:
    return None

  encoded = tokenizer(
      sentences,
      padding=True,
      truncation=True,
      max_length=metadata["max_tokens"],
      return_tensors="pt",
  ).to(device)

  outputs = indobert(**encoded)
  token_embeddings = outputs.last_hidden_state
  attention_mask = (
      encoded["attention_mask"]
      .unsqueeze(-1)
      .expand(token_embeddings.size())
      .float()
  )
  sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
  sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
  sentence_embeddings = sum_embeddings / sum_mask

  seq_input = sentence_embeddings.unsqueeze(0)
  logits = lstm_model(seq_input)
  probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

  return {
      raw_name.capitalize(): float(probs[idx] * 100.0)
      for idx, raw_name in enumerate(metadata["target_names"])
  }


# DATA CONTOH

CONTOH_CERITA = {
    "Legenda": (
        "Dahulu kala di Bengkulu, hiduplah seorang putri cantik bernama Putri"
        " Sedaro Putih. Karena kecantikannya, banyak raja ingin meminangnya"
        " hingga memicu perselisihan besar. Untuk melindungi rakyatnya, ia"
        " bertapa di tepi pantai hingga menjelma menjadi batu karang yang"
        " hingga kini dipercaya masyarakat sebagai asal-usul nama tempat"
        " tersebut."
    ),
    "Mitos": (
        "Masyarakat di pesisir selatan memercayai bahwa laut selatan dijaga oleh"
        " penguasa gaib bernama Nyi Roro Kidul. Konon, siapa pun yang mengenakan"
        " pakaian berwarna hijau di tepi pantai akan ditarik ombak ke dalam"
        " istana bawah laut. Kepercayaan turun-temurun ini membuat warga selalu"
        " menjaga tata krama saat berada di pesisir."
    ),
    "Fabel": (
        "Di sebuah hutan yang lebat, Kancil yang cerdik sedang mencari cara"
        " menyeberangi sungai yang dipenuhi buaya lapar. Ia pun berseru bahwa"
        " Raja Hutan memerintahkannya menghitung jumlah buaya untuk pembagian"
        " daging segar. Para buaya berbaris rapi di permukaan air, sehingga"
        " Kancil berhasil melompati punggung mereka hingga ke seberang."
    ),
}

DESKRIPSI_GENRE = {
    "Legenda": (
        "Cerita rakyat yang dianggap pernah terjadi oleh masyarakat setempat,"
        " sering berkaitan dengan asal-usul nama tempat, gunung, atau tokoh"
        " sejarah."
    ),
    "Mitos": (
        "Cerita prosa rakyat yang dianggap benar-benar terjadi serta suci oleh"
        " empunya cerita, umumnya berlatar masa lampau dan berkaitan dengan"
        " kekuatan gaib atau dewa."
    ),
    "Fabel": (
        "Cerita rakyat yang menjadikan hewan sebagai tokoh utama dengan"
        " perilaku menyerupai manusia serta mengandung pesan moral."
    ),
}

if "teks_cerita" not in st.session_state:
  st.session_state.teks_cerita = CONTOH_CERITA["Legenda"]
if "hasil_prediksi" not in st.session_state:
  st.session_state.hasil_prediksi = None


def set_contoh(genre):
  st.session_state.teks_cerita = CONTOH_CERITA[genre]
  st.session_state.hasil_prediksi = None


def bersihkan_teks():
  st.session_state.teks_cerita = ""
  st.session_state.hasil_prediksi = None






# render halaman utama
try:
  tokenizer, indobert, lstm_model, device, metadata = load_klastra_pipeline(
      MODEL_PATH
  )
  model_ready = True
except Exception as e:
  model_ready = False
  st.error(f"Gagal memuat `{MODEL_PATH}`: {e}")

# --- HERO HEADER ---
st.markdown(
    '<div class="hero-card">'
    '<div class="hero-pill">IndoBERT + Sentence-LSTM</div>'
    '<h1 class="hero-title">KLASTRA</h1>'
    '<p class="hero-subtitle">Sistem Klasifikasi Otomatis Teks Cerita Rakyat'
    " Indonesia</p>"
    "</div>",
    unsafe_allow_html=True,
)

# --- INPUT CARD ---
with st.container(border=True):
  col_lbl, col_b1, col_b2, col_b3, col_space, col_gear = st.columns(
      [1.45, 0.95, 0.85, 0.85, 0.65, 0.55], vertical_alignment="center"
  )
  with col_lbl:
    st.markdown(
        "<span style='font-size: 13px; font-weight: 700; color:"
        " #0A1445;'>Contoh Cepat:</span>",
        unsafe_allow_html=True,
    )
  with col_b1:
    st.button(
        "Legenda",
        on_click=set_contoh,
        args=("Legenda",),
        use_container_width=True,
    )
  with col_b2:
    st.button(
        "Mitos", on_click=set_contoh, args=("Mitos",), use_container_width=True
    )
  with col_b3:
    st.button(
        "Fabel", on_click=set_contoh, args=("Fabel",), use_container_width=True
    )
  with col_gear:
    if model_ready:
      with st.popover("⚙️", help="Spesifikasi Model"):
        st.markdown("**Konfigurasi Model Terlatih**")
        st.caption(
            f"• **Backbone:** `{metadata['model_name']}`\n"
            f"• **Input Dim:** `{metadata['input_dim']}`\n"
            f"• **Hidden Units:** `{metadata['hidden_dim']}`\n"
            f"• **Dropout:** `{metadata['dropout']}`\n"
            f"• **Learning Rate:** `{metadata['learning_rate']}`\n"
            f"• **Max Tokens:** `{metadata['max_tokens']}`\n"
            f"• **Classes:** `{', '.join(metadata['target_names'])}`\n"
            f"• **Runtime:** `{metadata['device'].upper()}`"
        )

  teks_input = st.text_area(
      label="Teks Cerita Rakyat",
      key="teks_cerita",
      height=185,
      label_visibility="collapsed",
      placeholder="Tempel atau ketik teks cerita rakyat Indonesia di sini...",
  )

  daftar_kalimat = split_sentences(teks_input)
  col_info, col_clear = st.columns([3.5, 1], vertical_alignment="center")
  with col_info:
    st.markdown(
        "<span style='font-size: 12.5px; font-weight: 600; color:"
        f" #64748B;'>{len(daftar_kalimat)} kalimat terdeteksi</span>",
        unsafe_allow_html=True,
    )
  with col_clear:
    st.button(
        "Bersihkan",
        key="btn_clear",
        on_click=bersihkan_teks,
        use_container_width=True,
    )

  st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

  if st.button(
      "Klasifikasikan Cerita",
      type="primary",
      use_container_width=True,
      disabled=not model_ready,
  ):
    if daftar_kalimat:
      with st.spinner("Mengekstrak representasi IndoBERT & memprediksi..."):
        st.session_state.hasil_prediksi = predict_cerita(
            teks_input, tokenizer, indobert, lstm_model, device, metadata
        )
    else:
      st.warning("Silakan masukkan teks cerita terlebih dahulu.")

# RESULT CARD 
if st.session_state.hasil_prediksi:
  probs = st.session_state.hasil_prediksi
  sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
  top_genre, top_score = sorted_probs[0]
  deskripsi = DESKRIPSI_GENRE.get(top_genre, "")

  bars_html = "".join([
      f'<div class="prob-item">'
      f'<div class="prob-meta">'
      f'<span class="{"prob-name-active" if genre == top_genre else "prob-name-inactive"}">{genre}</span>'
      f'<span class="{"prob-score-active" if genre == top_genre else "prob-score-inactive"}">{score:.1f}%</span>'
      f"</div>"
      f'<div class="prob-track">'
      f'<div class="{"prob-fill-active" if genre == top_genre else "prob-fill-inactive"}" style="width: {score}%;"></div>'
      f"</div>"
      f"</div>"
      for genre, score in sorted_probs
  ])

  result_html = (
      f'<div class="result-card">'
      f'<div class="result-header">'
      f'<span class="result-eyebrow">HASIL KLASIFIKASI</span>'
      f'<span class="confidence-badge">Confidence {top_score:.1f}%</span>'
      f"</div>"
      f'<h2 class="result-genre">{top_genre}</h2>'
      f'<p class="result-desc">{deskripsi}</p>'
      f"{bars_html}"
      f"</div>"
  )

  st.markdown(result_html, unsafe_allow_html=True)
