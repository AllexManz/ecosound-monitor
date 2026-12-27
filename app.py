"""Streamlit dashboard for acoustic biodiversity observations."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from ecosound_monitor.alerts import detect_drops, validate_history
from ecosound_monitor.audio import analyze_wav

st.set_page_config(page_title="EcoSound Monitor", page_icon="🌿", layout="wide")
st.title("🌿 EcoSound Monitor")
st.caption("Прототип акустического мониторинга птиц на природных участках")
st.info("Модель оценивает звуковые кадры с классом Bird. Это индикатор активности, а не число птиц или видов.")

tab_audio, tab_history = st.tabs(["Анализ записей", "История и предупреждения"])

with tab_audio:
    site = st.text_input("Название участка", value="Участок A")
    uploads = st.file_uploader("Загрузите WAV-записи", type=["wav"], accept_multiple_files=True)
    if uploads and st.button("Анализировать", type="primary"):
        output = []
        progress = st.progress(0, text="Загружаю модель и анализирую записи…")
        for index, uploaded in enumerate(uploads):
            try:
                result = analyze_wav(uploaded.getvalue())
                output.append(
                    {
                        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
                        "site": site,
                        "file": uploaded.name,
                        "duration_seconds": round(result["duration_seconds"], 2),
                        "bird_score": round(result["bird_score"], 4),
                        "top_class": result["top_class"],
                    }
                )
            except Exception as error:
                st.error(f"Не удалось обработать {uploaded.name}: {error}")
            progress.progress((index + 1) / len(uploads), text=f"Обработано {index + 1} из {len(uploads)}")

        if output:
            result_frame = pd.DataFrame(output)
            st.subheader("Результаты")
            st.dataframe(result_frame, use_container_width=True, hide_index=True)
            st.bar_chart(result_frame.set_index("file")["bird_score"], y_label="Оценка Bird (0–1)")
            st.download_button(
                "Скачать оценки CSV",
                result_frame.to_csv(index=False).encode("utf-8-sig"),
                file_name="ecosound_results.csv",
                mime="text/csv",
            )

with tab_history:
    st.write("Загрузите историю наблюдений или откройте демонстрационный пример.")
    history_upload = st.file_uploader("CSV: timestamp, site, bird_score", type=["csv"], key="history")
    if history_upload:
        history = pd.read_csv(history_upload)
    else:
        history = pd.read_csv(Path(__file__).parent / "data" / "example_history.csv")
        st.caption("Показан пример с синтетическими значениями, не реальными экологическими измерениями.")
    try:
        history = validate_history(history)
        st.line_chart(history, x="timestamp", y="bird_score", color="site", y_label="Оценка Bird (0–1)")
        alerts = detect_drops(history)
        if alerts.empty:
            st.warning("Для проверки сигнала нужно минимум пять наблюдений на участке.")
        else:
            flagged = alerts[alerts["alert"]]
            if flagged.empty:
                st.success("Резкого снижения по выбранному правилу не найдено.")
            else:
                st.warning("Проверьте участки с заметным снижением оценки Bird:")
                st.dataframe(flagged, use_container_width=True, hide_index=True)
            st.caption("Сигнал: последнее значение ниже половины медианы четырёх предыдущих наблюдений.")
    except ValueError as error:
        st.error(str(error))
