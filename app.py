from pathlib import Path
import pickle
import warnings
import pandas as pd
import streamlit as st
import prepare

HERE = Path(__file__).resolve().parent
st.title("Цена подержанного автомобиля")
st.caption("Линейная модель по данным учебного задания")
raw = pd.read_csv(HERE / "cars_train.csv")
st.subheader("Что есть в данных")
graphs = st.columns(2)
price = pd.cut(raw.selling_price, bins=18).value_counts(sort=False)
price.index = [f"{int(interval.left):,}–{int(interval.right):,}" for interval in price.index]
graphs[0].caption("Распределение цены")
graphs[0].bar_chart(price.rename("Машин"))
graphs[1].caption("Медианная цена по типу топлива")
graphs[1].bar_chart(raw.groupby("fuel").selling_price.median().rename("Цена"))
st.subheader("Прогноз")
sample = raw.drop(columns="selling_price").head(8)
st.download_button("Скачать пример CSV", sample.to_csv(index=False), "example.csv", "text/csv")
uploaded = st.file_uploader("CSV с характеристиками", type=["csv"])
show_example = st.checkbox("Показать прогноз для примера")
if uploaded is not None or show_example:
    try:
        values = pd.read_csv(uploaded) if uploaded is not None else sample
        with (HERE / "model.pickle").open("rb") as source:
            model = pickle.load(source)
        required = set()
        for name, _, columns in model["preprocess"].transformers_:
            if name != "remainder":
                required.update(columns)
        needed = required.intersection(sample.columns)
        needed.update({"mileage", "engine", "max_power"})
        if "max_torque_rpm" in required:
            needed.add("torque")
        missing = sorted(needed.difference(values.columns))
        if missing:
            st.error("Не хватает столбцов: " + ", ".join(missing))
        elif values.empty:
            st.error("CSV не содержит строк.")
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Found unknown categories")
                predictions = model.predict(values)
            st.caption("Цена дана в единицах исходного набора данных.")
            st.dataframe(values.assign(predicted_price=predictions.round(2)))
    except (ValueError, KeyError, TypeError, OSError) as error:
        st.error(f"Проверьте CSV: {error}")
st.subheader("Коэффициенты модели")
weights = pd.read_csv(HERE / "coefficients.csv",index_col=0)["weight"]
st.caption("Показаны 15 коэффициентов с наибольшим модулем. Числовые признаки стандартизованы.")
st.bar_chart(weights.reindex(weights.abs().nlargest(15).index).rename("Коэффициент"), horizontal=True)
