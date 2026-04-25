import streamlit as st
import threading
import os
import time
from main import main as start_telegram_bot

# --- UI STREAMLIT ---
st.set_page_config(page_title="Stock Scalper Bot", page_icon="🚀")

st.title("🚀 Premium Stock Scalper Bot")
st.markdown("""
Aplikasi ini menjalankan bot Telegram untuk scalping saham IHSG di latar belakang.
Sistem menggunakan **Machine Learning Ensemble** dengan RAM 16GB dari Hugging Face.
""")

st.divider()

# Status Bot
status_placeholder = st.empty()

# Fungsi untuk menjalankan bot di thread terpisah
def run_bot_thread():
    try:
        start_telegram_bot()
    except Exception as e:
        st.error(f"Error running bot: {e}")

# Inisialisasi Thread
if 'bot_thread' not in st.session_state:
    st.session_state.bot_started = True
    thread = threading.Thread(target=run_bot_thread, daemon=True)
    thread.start()
    st.session_state.bot_thread = thread
    st.success("✅ Bot Telegram telah diaktifkan!")
else:
    st.info("ℹ️ Bot sedang berjalan di latar belakang.")

# Kontrol Sederhana
st.write("### Monitoring")
st.write(f"Sinyal Terakhir di-scan: {time.strftime('%H:%M:%S')}")
if st.button("Refresh UI"):
    st.rerun()

st.sidebar.markdown("""
### 🛠 Cara Setup:
1. Pergi ke tab **Settings** di Space ini.
2. Cari bagian **Variables and Secrets**.
3. Tambahkan **Secret** berikut:
   - `TELEGRAM_BOT_TOKEN`: Token bot Anda.
   - `SUPABASE_URL`: URL Supabase Anda.
   - `SUPABASE_KEY`: Key Supabase Anda.
""")
