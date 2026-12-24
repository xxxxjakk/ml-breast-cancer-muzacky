import json, joblib, pandas as pd, streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Prediksi Kanker Payudara", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#D6336C 0%,#9C36B5 100%); color:#fff; padding: 28px 32px;
       border-radius: 18px; margin-bottom: 18px;}
.hero h1 {color:#fff; margin:0; font-size: 2.1rem;}
.hero p {color:#FCE7F3; margin:6px 0 0 0; font-size: 1rem;}
.chip {display:inline-block; background:rgba(255,255,255,.18); color:#fff; padding:4px 12px;
       border-radius:999px; font-size:.82rem; margin:10px 8px 0 0;}
.card {border-radius:16px; padding:22px 26px; margin: 8px 0 14px 0;}
.card.good {background:#ECFDF5; border:1px solid #6EE7B7; color:#065F46;}
.card.bad  {background:#FEF2F2; border:1px solid #FCA5A5; color:#991B1B;}
.card h2 {margin:0; font-size:1.9rem; color:inherit;}
.card p {margin:4px 0 0 0; color:inherit;}
.bar {height:14px; border-radius:8px; background:#E5E7EB; overflow:hidden; margin:4px 0 12px 0;}
.bar > div {height:100%; border-radius:8px;}
.lbl {display:flex; justify-content:space-between; font-size:.9rem; color:#374151;}
.kpi {background:#FDF2F6; border:1px solid #F9D5E5; border-radius:14px; padding:14px 18px; text-align:center;}
.kpi b {display:block; font-size:1.6rem; color:#9D174D;}
.kpi span {font-size:.82rem; color:#6B7280;}
.note {font-size:.8rem; color:#6B7280;}
</style>
""", unsafe_allow_html=True)

def rapikan(df):
    # terima format CSV lama maupun baru
    df = df.rename(columns={"CV F1": "F1 CV (mean)", "F1": "F1 Uji", "Best Params": "Parameter Terbaik"})
    for c in ["F1 CV (mean)", "F1 CV (std)", "Accuracy", "Recall", "AUC"]:
        if c not in df.columns: df[c] = float("nan")
    return df

@st.cache_resource
def load():
    return joblib.load("model.joblib"), json.load(open("meta.json")), load_breast_cancer(as_frame=True), rapikan(pd.read_csv("hasil_model.csv"))

model, meta, ds, hasil = load()
feats = meta["features"]; X, y = ds.data, ds.target
for f, m in zip(feats, meta["mean"]):
    st.session_state.setdefault(f, float(m))
def isi(n):
    for f in feats: st.session_state[f] = float(n[f])

# ---------- sidebar
with st.sidebar:
    st.markdown("### 👤 Identitas")
    st.markdown("**Muhammad Muzacky**  \nNPM 202343500522  \nKelas R7F")
    st.divider()
    st.markdown("### ⚙️ Informasi Model")
    st.markdown(f"**Algoritma:** {meta['best']}  \n**Dataset:** Breast Cancer Wisconsin  \n**Sampel:** 569  \n**Fitur:** 30")
    st.divider()
    st.caption("Proyek Akhir Machine Learning. Aplikasi ini hanya untuk pembelajaran dan bukan alat diagnosis medis.")

# ---------- hero
st.markdown(f"""
<div class="hero">
  <h1>🩺 Prediksi Tumor Payudara</h1>
  <p>Klasifikasi tumor ganas atau jinak dari hasil pengukuran inti sel.</p>
  <span class="chip">Model: {meta['best']}</span><span class="chip">Dataset: Breast Cancer Wisconsin</span><span class="chip">30 fitur numerik</span>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Prediksi", "📊 Performa Model", "ℹ️ Tentang Data"])

# ---------- tab prediksi
with tab1:
    st.markdown("**1. Isi data pengukuran** (pakai contoh cepat atau geser slider)")
    c1, c2, c3 = st.columns(3)
    c1.button("🟢 Contoh kasus jinak", on_click=isi, args=(X[y == 1].iloc[0],), width="stretch")
    c2.button("🔴 Contoh kasus ganas", on_click=isi, args=(X[y == 0].iloc[0],), width="stretch")
    c3.button("↺ Reset ke rata-rata", on_click=isi, args=(dict(zip(feats, meta["mean"])),), width="stretch")

    vals = {}
    tabs = st.tabs(["Nilai rata-rata (mean)", "Galat baku (standard error)", "Nilai terburuk (worst)"])
    for tb, jenis in zip(tabs, ["mean", "error", "worst"]):
        with tb:
            with st.container(border=True):
                cols = st.columns(3)
                grup = [(i, f) for i, f in enumerate(feats) if (f.endswith(" error") if jenis == "error" else f.startswith(jenis))]
                for k, (i, f) in enumerate(grup):
                    with cols[k % 3]:
                        vals[f] = st.slider(f.replace("mean ", "").replace(" error", "").replace("worst ", "").title(),
                                            float(meta["min"][i]), float(meta["max"][i]), key=f)

    st.markdown("**2. Jalankan prediksi**")
    if st.button("🔬 Prediksi Sekarang", type="primary", width="stretch"):
        x = pd.DataFrame([vals])[feats]
        pred = model.predict(x)[0]; pb = model.predict_proba(x)[0]
        pj, pg = pb[1] * 100, pb[0] * 100
        if pred == 1:
            st.markdown(f'<div class="card good"><h2>✅ JINAK (Benign)</h2><p>Model memprediksi tumor bersifat jinak dengan keyakinan {pj:.1f}%.</p></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="card bad"><h2>⚠️ GANAS (Malignant)</h2><p>Model memprediksi tumor bersifat ganas dengan keyakinan {pg:.1f}%.</p></div>', unsafe_allow_html=True)
        r1, r2 = st.columns([1, 1.2])
        with r1:
            st.markdown("**Probabilitas kelas**")
            st.markdown(f'<div class="lbl"><span>Jinak</span><b>{pj:.1f}%</b></div><div class="bar"><div style="width:{pj}%;background:#10B981"></div></div>'
                        f'<div class="lbl"><span>Ganas</span><b>{pg:.1f}%</b></div><div class="bar"><div style="width:{pg}%;background:#EF4444"></div></div>', unsafe_allow_html=True)
            st.markdown('<p class="note">Hasil prediksi model machine learning, bukan diagnosis medis. Konsultasikan dengan tenaga kesehatan.</p>', unsafe_allow_html=True)
        with r2:
            st.markdown("**Fitur yang paling menyimpang dari rata-rata data**")
            z = ((x.iloc[0] - X.mean()) / X.std()).round(2)
            top = z.reindex(z.abs().sort_values(ascending=False).head(8).index)[::-1]
            st.bar_chart(top.rename("Skor z (simpangan dari rata-rata)"), horizontal=True, color="#D6336C")

# ---------- tab performa
with tab2:
    b = hasil[hasil["Model"] == meta["best"]].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    for col, (nm, v) in zip([k1, k2, k3, k4], [("Akurasi uji", b["Accuracy"]), ("Recall", b["Recall"]), ("F1 CV", b["F1 CV (mean)"]), ("AUC", b["AUC"])]):
        col.markdown(f'<div class="kpi"><b>{"-" if pd.isna(v) else f"{v*100:.1f}%"}</b><span>{nm}</span></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown(f"##### Perbandingan tiga algoritma (model terpilih: {meta['best']})")
    st.dataframe(hasil.round(4), hide_index=True, width="stretch")
    a, c = st.columns(2)
    a.image("perbandingan_model.png", caption="Perbandingan metrik pada data uji")
    c.image("confusion_matrix.png", caption="Confusion matrix model terbaik")
    st.image("feature_importance.png", caption="10 fitur terpenting (Random Forest)")

# ---------- tab data
with tab3:
    d1, d2, d3 = st.columns(3)
    for col, (nm, v) in zip([d1, d2, d3], [("Jumlah sampel", "569"), ("Fitur numerik", "30"), ("Kelas", "Jinak 357 / Ganas 212")]):
        col.markdown(f'<div class="kpi"><b>{v}</b><span>{nm}</span></div>', unsafe_allow_html=True)
    st.markdown("##### Tentang dataset")
    st.write("Breast Cancer Wisconsin (Diagnostic) berasal dari UCI Machine Learning Repository. Fitur dihitung dari citra hasil Fine Needle Aspiration: 10 karakteristik inti sel (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), masing-masing dalam bentuk mean, standard error, dan worst.")
    st.markdown("##### Contoh data")
    st.dataframe(X.head(10).round(3), width="stretch")
