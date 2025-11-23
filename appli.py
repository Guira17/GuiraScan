import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os
import time

# --- SOLUTION : Script JavaScript pour éviter l'erreur removeChild ---
st.markdown("""
<script>
// Prévenir les erreurs removeChild
if (window.originalRemoveChild === undefined) {
    window.originalRemoveChild = Node.prototype.removeChild;
    Node.prototype.removeChild = function(child) {
        if (child.parentNode !== this) {
            return child;
        }
        return window.originalRemoveChild.call(this, child);
    }
}
</script>
""", unsafe_allow_html=True)

# --- CONFIGURATION PAGE ---
st.set_page_config(
    page_title="GuiraScan - Détection Intelligente",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- STYLE PERSONNALISÉ AMÉLIORÉ (MEILLEUR CONTRASTE) ---
st.markdown("""
<style>
    .main-header {
        font-size: 3rem !important;
        color: #1a5d1a !important;
        text-align: center;
        margin-bottom: 0;
        font-weight: 700;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem !important;
        color: #2d5016 !important;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 500;
    }
    .card {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 2rem;
        margin: 1rem 0;
        border-left: 5px solid #1a5d1a;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .result-success {
        background-color: #e8f5e8;
        color: #155724 !important;
        padding: 1.5rem;
        border-radius: 8px;
        border: 2px solid #28a745;
        font-size: 1.3rem;
        font-weight: bold;
        text-align: center;
    }
    .result-error {
        background-color: #fde8e8;
        color: #721c24 !important;
        padding: 1.5rem;
        border-radius: 8px;
        border: 2px solid #dc3545;
        font-size: 1.3rem;
        font-weight: bold;
        text-align: center;
    }
    .upload-section {
        border: 2px dashed #1a5d1a;
        border-radius: 10px;
        padding: 3rem;
        text-align: center;
        background-color: #f8fff8;
        margin: 2rem 0;
    }
    .upload-section h3 {
        color: #1a5d1a !important;
        font-weight: 600;
    }
    .upload-section p {
        color: #2d5016 !important;
    }
    .confidence-bar {
        height: 25px;
        background-color: #e9ecef;
        border-radius: 10px;
        margin: 15px 0;
        overflow: hidden;
    }
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #1a5d1a, #28a745);
        border-radius: 10px;
    }
    .section-title {
        color: #1a5d1a !important;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .info-text {
        color: #333333 !important;
        font-size: 1rem;
    }
    .sidebar-header {
        background: linear-gradient(135deg, #1a5d1a, #28a745);
        padding: 1.5rem;
        border-radius: 10px;
        color: white !important;
        text-align: center;
    }
    .sidebar-header h2, .sidebar-header p {
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# --- SOLUTION : Rechargement périodique ---
if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = time.time()

if time.time() - st.session_state.last_refresh > 3600:
    st.session_state.last_refresh = time.time()
    st.experimental_rerun()

# --- HEADER AVEC MEILLEUR CONTRASTE ---
st.markdown('<h1 class="main-header">🌿 GuiraScan</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Détection intelligente de remplissage des poubelles par IA</p>', unsafe_allow_html=True)

# --- CHARGEMENT DU MODÈLE ---
@st.cache_resource
def load_my_model():
    try:
        return load_model("poubelle_model_tf212.h5", compile=False)
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle : {e}")
        return None

model = load_my_model()

# --- SECTION UPLOAD AVEC MEILLEUR CONTRASTE ---
st.markdown("""
<div class="upload-section">
    <h3>📤 Téléchargez une image de poubelle</h3>
    <p>Formats supportés : JPG, PNG, JPEG</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(" ", type=["jpg", "png", "jpeg"], label_visibility="collapsed")

# --- AFFICHAGE DES RÉSULTATS ---
if uploaded_file:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h3 class="section-title">📷 Image analysée</h3>', unsafe_allow_html=True)
        img = Image.open(uploaded_file)
        st.image(img, caption="Image téléchargée", use_column_width=True)
    
    with col2:
        st.markdown('<h3 class="section-title">📊 Résultats de l\'analyse</h3>', unsafe_allow_html=True)
        
        if model:
            # Prétraitement
            img_array = image.img_to_array(img.resize((224, 224)))
            img_array = np.expand_dims(img_array / 255.0, axis=0)

            # Prédiction
            try:
                pred = model.predict(img_array, verbose=0)[0][0]
            except Exception as e:
                st.error(f"Erreur lors de la prédiction : {e}")
                pred = 0.0

            # Logique de prédiction (corrigée)
            if pred < 0.5:
                label = "Poubelle PLEINE"
                confidence = 1 - pred
                st.markdown(f'<div class="result-error">⚠️ {label}</div>', unsafe_allow_html=True)
            else:
                label = "Poubelle VIDE"
                confidence = pred
                st.markdown(f'<div class="result-success">✅ {label}</div>', unsafe_allow_html=True)

            # Barre de confiance
            st.markdown('<p class="info-text"><strong>Niveau de confiance :</strong></p>', unsafe_allow_html=True)
            confidence_percent = confidence * 100
            st.markdown(f"""
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: {confidence_percent}%"></div>
            </div>
            <div style="text-align: center; font-weight: bold; font-size: 1.3rem; color: #1a5d1a;">
                {confidence_percent:.1f}%
            </div>
            """, unsafe_allow_html=True)
            
            # Indicateur visuel supplémentaire
            if confidence > 0.8:
                st.success("🎯 Précision élevée")
            elif confidence > 0.6:
                st.warning("📊 Précision moyenne")
            else:
                st.info("📉 Précision faible")

            # Section débogage (optionnelle)
            with st.expander("🔍 Détails techniques"):
                st.markdown('<p class="info-text"><strong>Valeur de prédiction brute :</strong> {:.4f}</p>'.format(pred), unsafe_allow_html=True)
                st.markdown('<p class="info-text"><strong>Seuil de décision :</strong> 0.5</p>', unsafe_allow_html=True)
                st.markdown('<p class="info-text"><strong>Interprétation :</strong> {:.4f} < 0.5 = {}</p>'.format(pred, pred < 0.5), unsafe_allow_html=True)

# --- SIDEBAR AMÉLIORÉ ---
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h2>🌿 GuiraScan</h2>
        <p>Détection IA de remplissage des poubelles</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown('<h3 class="section-title">📥 Téléchargement</h3>', unsafe_allow_html=True)
    if os.path.exists("poubelle_model_tf212.h5"):
        with open("poubelle_model_tf212.h5", "rb") as file:
            btn = st.download_button(
                label="📦 Télécharger le modèle IA",
                data=file,
                file_name="poubelle_model_tf212.h5",
                mime="application/octet-stream",
                use_container_width=True
            )
    else:
        st.warning("⚠️ Modèle non trouvé")
    
    st.markdown("---")
    
    st.markdown('<h3 class="section-title">ℹ️ Informations</h3>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-text">
    **Comment utiliser :**
    1. Téléchargez une image de poubelle
    2. L'IA analyse automatiquement
    3. Consultez les résultats
    
    **Fonctionnalités :**
    - Détection automatique
    - Niveau de confiance
    - Interface intuitive
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Informations techniques
    if st.checkbox("📊 Afficher les détails techniques"):
        st.markdown('<p class="info-text"><strong>Version Streamlit :</strong> {}</p>'.format(st.__version__), unsafe_allow_html=True)
        st.markdown('<p class="info-text"><strong>Dernier rafraîchissement :</strong> {}</p>'.format(time.ctime(st.session_state.last_refresh)), unsafe_allow_html=True)
        st.markdown('<p class="info-text"><strong>Statut :</strong> ✅ Application opérationnelle</p>', unsafe_allow_html=True)

# --- FOOTER ---
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #1a5d1a; margin-top: 3rem;">
    <p style="font-weight: 600;">🌍 <strong>GuiraScan</strong> - Solution intelligente pour une gestion optimisée des déchets</p>
    <p>Développé avec ❤️ pour un environnement plus propre</p>
</div>
""", unsafe_allow_html=True)