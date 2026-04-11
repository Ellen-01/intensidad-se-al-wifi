import subprocess, sys
try:
    import openpyxl
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl", "--quiet"])
    import openpyxl

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import lagrange
import pandas as pd

st.set_page_config(page_title="Analisis Numerico y Regresiones", layout="wide")

st.title("Modelado Estadistico e Interpolación Numérica")
st.markdown("Estudio de Propagación: Comportamiento de Señal WiFi frente a Distancia")
st.markdown("---")

# ── Sidebar: Ingreso de datos ──────────────────────────────────────────────
with st.sidebar:
    st.header("Configuracion de Datos")

    modo = st.radio("Metodo de ingreso", [
        "Datos predeterminados del proyecto",
        "Ingresar parámetros propios"
    ])

    x_default = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.35, 1.50,
                 1.65, 1.80, 1.95, 2.10, 2.25, 2.40, 2.55, 2.70, 2.85, 3.00]
    y_default = [-17, -21, -22, -24, -27, -29, -31, -33, -35, -36,
                 -39, -40, -42, -44, -45, -50, -53, -56, -59, -63]

    if modo == "Datos predeterminados del proyecto":
        x_vals = x_default
        y_vals = y_default
        xlabel = "Distancia (m)"
        ylabel = "Intensidad de señal (dBm)"
        st.success(f"{len(x_vals)} mediciones cargadas.")
    else:
        xlabel = st.text_input("Variable independiente (X)", value="X")
        ylabel = st.text_input("Variable dependiente (Y)", value="Y")
        x_input = st.text_area("Valores de X ", value="\n".join(map(str, x_default)), height=150)
        y_input = st.text_area("Valores de Y ", value="\n".join(map(str, y_default)), height=150)
        try:
            x_vals = [float(v.strip()) for v in x_input.strip().split("\n") if v.strip()]
            y_vals = [float(v.strip()) for v in y_input.strip().split("\n") if v.strip()]
            if len(x_vals) != len(y_vals) or len(x_vals) < 5:
                st.error("Error: X e Y deben tener la misma cantidad y ser al menos 5 datos.")
                st.stop()
            st.success(f"{len(x_vals)} datos registrados.")
        except:
            st.error("Error de formato en los datos.")
            st.stop()

    show_grid = st.toggle("Activar cuadrícula en graficos", value=True)

# calculos para regresiones 
x = np.array(x_vals, dtype=float)
y = np.array(y_vals, dtype=float)
n = len(x)
y_mean = np.mean(y)
St = np.sum((y - y_mean) ** 2)
Sy = np.std(y, ddof=1)
x_plot = np.linspace(x.min(), x.max(), 400)

tab_reg, tab_int = st.tabs(["Modelos de Regresión", "Interpolación Numérica"])

# Pestaña de regresiones 
with tab_reg:
    st.header("Ajuste de Curvas por Regresion")

    coef1 = np.polyfit(x, y, 1); y_lin = np.polyval(coef1, x)
    Sr_lin = np.sum((y - y_lin) ** 2); Syx_lin = np.sqrt(Sr_lin / (n - 2)); r2_lin = 1 - Sr_lin / St
    r_lin = np.sign(coef1[0]) * np.sqrt(r2_lin)

    coef2 = np.polyfit(x, y, 2); y_pol = np.polyval(coef2, x)
    Sr_pol = np.sum((y - y_pol) ** 2); Syx_pol = np.sqrt(Sr_pol / (n - 3)); r2_pol = 1 - Sr_pol / St
    r_pol = np.sqrt(r2_pol)

    def exponencial(x, A, B): return A * np.exp(B * x)
    try:
        popt, _ = curve_fit(exponencial, x, y, p0=[-15, 0.4], maxfev=10000)
        y_exp_vals = exponencial(x, *popt)
        Sr_exp = np.sum((y - y_exp_vals) ** 2); Syx_exp = np.sqrt(Sr_exp / (n - 2)); r2_exp = 1 - Sr_exp / St
        r_exp = np.sign(popt[1]) * np.sqrt(r2_exp)
        exp_ok = True
    except:
        exp_ok = False

    sub_r1, sub_r2, sub_r3, sub_rcomp = st.tabs([
        "Regresion Lineal", "Regresion Polinomial ",
        "Regresion Exponencial", "Comparacion General"
    ])

    def graficar_regresion(y_pred, label, color, r2_val):
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(x, y, color='black', s=40, label='Datos')
        ax.plot(x_plot, y_pred, color=color, lw=2, label=f'{label} (R²={r2_val:.4f})')
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend()
        ax.grid(show_grid, linestyle=':', alpha=0.5)
        return fig

    with sub_r1:
        st.subheader("Modelo de Regresion Lineal")
        st.pyplot(graficar_regresion(np.polyval(coef1, x_plot), "Lineal", "red", r2_lin), use_container_width=True)
        st.markdown("---")
        st.code(f"y = {coef1[0]:.4f}x + ({coef1[1]:.4f})")
        st.dataframe(pd.DataFrame({
            "Estadistico": ["R²", "r", "Sy", "Syx"],
            "Valor": [f"{r2_lin:.4f}", f"{r_lin:.4f}", f"{Sy:.4f}", f"{Syx_lin:.4f}"]
        }).set_index("Estadistico"), use_container_width=True)

    with sub_r2:
        st.subheader("Modelo de Regresion Polinomial")
        st.pyplot(graficar_regresion(np.polyval(coef2, x_plot), "Polinomial", "green", r2_pol), use_container_width=True)
        st.markdown("---")
        st.code(f"y = {coef2[0]:.4f}x² + ({coef2[1]:.4f})x + ({coef2[2]:.4f})")
        st.dataframe(pd.DataFrame({
            "Estadistico": ["R²", "r", "Sy", "Syx"],
            "Valor": [f"{r2_pol:.4f}", f"{r_pol:.4f}", f"{Sy:.4f}", f"{Syx_pol:.4f}"]
        }).set_index("Estadistico"), use_container_width=True)

    with sub_r3:
        if exp_ok:
            st.subheader("Modelo de Regresion Exponencial")
            st.pyplot(graficar_regresion(exponencial(x_plot, *popt), "Exponencial", "purple", r2_exp), use_container_width=True)
            st.markdown("---")
            st.code(f"y = {popt[0]:.4f} · e^({popt[1]:.4f}x)")
            st.dataframe(pd.DataFrame({
                "Estadistico": ["R²", "r", "Sy", "Syx"],
                "Valor": [f"{r2_exp:.4f}", f"{r_exp:.4f}", f"{Sy:.4f}", f"{Syx_exp:.4f}"]
            }).set_index("Estadistico"), use_container_width=True)
        else:
            st.warning("Modelo exponencial no convergente con los datos.")

    with sub_rcomp:
        st.subheader("Superposición de Datos y Regresiones")
        fig_rcomp, ax_rcomp = plt.subplots(figsize=(10, 4))
        ax_rcomp.scatter(x, y, color='black', s=40, zorder=5, label='Datos Experimentales')
        ax_rcomp.plot(x_plot, np.polyval(coef1, x_plot), color='red', label='Lineal')
        ax_rcomp.plot(x_plot, np.polyval(coef2, x_plot), color='green', ls='--', label='Polinomial')
        if exp_ok:
            ax_rcomp.plot(x_plot, exponencial(x_plot, *popt), color='purple', ls=':', label='Exponencial')
        ax_rcomp.set_xlabel(xlabel); ax_rcomp.set_ylabel(ylabel)
        ax_rcomp.legend(); ax_rcomp.grid(show_grid, linestyle=':', alpha=0.5)
        st.pyplot(fig_rcomp, use_container_width=True)
        st.markdown("---")
        filas_reg = {
            "Estadistico": ["R²", "r", "Sy", "Syx"],
            "Lineal": [f"{r2_lin:.4f}", f"{r_lin:.4f}", f"{Sy:.4f}", f"{Syx_lin:.4f}"],
            "Polinomial": [f"{r2_pol:.4f}", f"{r_pol:.4f}", f"{Sy:.4f}", f"{Syx_pol:.4f}"]
        }
        if exp_ok:
            filas_reg["Exponencial"] = [f"{r2_exp:.4f}", f"{r_exp:.4f}", f"{Sy:.4f}", f"{Syx_exp:.4f}"]
        st.dataframe(pd.DataFrame(filas_reg).set_index("Estadistico"), use_container_width=True)

# Interpolacion lagrange
with tab_int:
    st.header("Polinomios de Interpolacion de Lagrange")

    # Carga de archivo Excel 
    st.subheader("Cargar datos desde archivo Excel")
    uploaded_file = st.file_uploader(
        "Sube tu archivo",
        type=["xlsx"]
    )

    x_int, y_int = x.copy(), y.copy()
    xlabel_int, ylabel_int = xlabel, ylabel

    if uploaded_file is not None:
        try:
            # leer todas las hojas disponibles 
            xl = pd.ExcelFile(uploaded_file)
            sheet_names = xl.sheet_names

            # Selector de hoja si hay mas de una
            if len(sheet_names) > 1:
                hoja = st.selectbox("Selecciona la hoja a usar:", sheet_names)
            else:
                hoja = sheet_names[0]

            # leer la hoja sin asumir encabezados 
            df_raw = pd.read_excel(uploaded_file, sheet_name=hoja, header=None)
            df_raw = df_raw.dropna(how="all").reset_index(drop=True)

            #  detectar todas las columnas numericas 
            data_start = None
            col_labels = {} 

            for i, row in df_raw.iterrows():
                num_count = sum(1 for v in row if pd.notna(pd.to_numeric(v, errors="coerce")))
                if num_count >= 2:
                    data_start = i
                    for col_i in range(len(row)):
                        for j in range(i - 1, -1, -1):
                            lbl = str(df_raw.iloc[j, col_i]).strip()
                            if lbl.lower() not in ("nan", "") and not lbl.replace(".", "").replace("-", "").isnumeric():
                                col_labels[col_i] = lbl
                                break
                    break

            if data_start is None:
                st.error("No se encontraron filas numericas en el archivo.")
            else:
                # construir DataFrame de datos 
                df_data_all = df_raw.iloc[data_start:].copy().reset_index(drop=True)
                # Convertir todas las columnas a numerico
                df_data_all = df_data_all.apply(pd.to_numeric, errors="coerce")
                # Eliminar columnas completamente vacias
                df_data_all = df_data_all.dropna(axis=1, how="all")
                df_data_all.columns = [
                    col_labels.get(c, f"Col {c+1}")
                    for c in df_raw.iloc[data_start:].columns[:len(df_data_all.columns)]
                ]

                all_cols = df_data_all.columns.tolist()

                # selector de columnas X,Y 
                if len(all_cols) >= 2:
                    col1, col2 = st.columns(2)
                    with col1:
                        col_x_sel = st.selectbox("Columna X :", all_cols, index=0)
                    with col2:
                        remaining = [c for c in all_cols if c != col_x_sel]
                        col_y_sel = st.selectbox("Columna Y :", remaining, index=0)

                    df_final = df_data_all[[col_x_sel, col_y_sel]].dropna()

                    if len(df_final) >= 3:
                        x_int = df_final[col_x_sel].values.astype(float)
                        y_int = df_final[col_y_sel].values.astype(float)
                        xlabel_int = col_x_sel
                        ylabel_int = col_y_sel
                        st.success(f"{len(x_int)} puntos cargados — X: '{xlabel_int}' | Y: '{ylabel_int}'.")
                        with st.expander("Vista previa de los datos cargados"):
                            st.dataframe(df_final.reset_index(drop=True), use_container_width=True)
                    else:
                        st.error("Las columnas seleccionadas tienen menos de 3 filas con datos. Elige otras columnas.")
                else:
                    st.error("El archivo no tiene suficientes columnas numericas.")
        except Exception as e:
            st.error(f"Error al leer el archivo: {e}")
    else:
        st.info("No se cargo ningun archivo. Se utilizan los datos del sidebar.")

    # Cálculos de Interpolación 
    n_int = len(x_int)
    x_plot_int = np.linspace(x_int.min(), x_int.max(), 600)

    # Nodos para cada grado
    idx_g1 = [0, n_int - 1]
    idx_g2 = [0, n_int // 2, n_int - 1]
    idx_g3 = [0, n_int // 3, 2 * n_int // 3, n_int - 1]
    idx_g4 = [0, n_int // 4, n_int // 2, 3 * n_int // 4, n_int - 1]

    poly_g1 = lagrange(x_int[idx_g1], y_int[idx_g1])
    poly_g2 = lagrange(x_int[idx_g2], y_int[idx_g2])
    poly_g3 = lagrange(x_int[idx_g3], y_int[idx_g3])
    poly_g4 = lagrange(x_int[idx_g4], y_int[idx_g4])

    # Error relativo en cada punto de datos
    err_g1 = np.abs((y_int - poly_g1(x_int)) / y_int) * 100
    err_g2 = np.abs((y_int - poly_g2(x_int)) / y_int) * 100
    err_g3 = np.abs((y_int - poly_g3(x_int)) / y_int) * 100
    err_g4 = np.abs((y_int - poly_g4(x_int)) / y_int) * 100

    st.markdown("---")

    # ── Grafica de Las 4 interpolaciones superpuestas sobre los datos 
    st.subheader("Las 4 Interpolaciones Superpuestas")

    fig_sup, ax_sup = plt.subplots(figsize=(12, 5))

    configs = [
        (poly_g1, idx_g1, 'blue',   '-',  'o', 'Lineal'),
        (poly_g2, idx_g2, 'green',  '--', 's', 'Cuadratica'),
        (poly_g3, idx_g3, 'orange', '-.', '^', 'Cubica'),
        (poly_g4, idx_g4, 'red',    ':',  'D', 'Cuartica'),
    ]

    # Datos experimentales al fondo
    ax_sup.scatter(x_int, y_int, color='black', s=30, zorder=3, alpha=0.4, label='Datos experimentales')

    for poly, idx, color, ls, marker, label in configs:
        # Curva continua
        ax_sup.plot(x_plot_int, poly(x_plot_int), color=color, lw=2, ls=ls, alpha=0.85)
        # Nodos usados para construir el polinomio 
        ax_sup.scatter(x_int[idx], y_int[idx],
                       color=color, marker=marker, s=100, zorder=5,
                       edgecolors='black', linewidths=0.8, label=f'{label} — nodos')

    ax_sup.set_xlabel(xlabel_int, fontsize=12)
    ax_sup.set_ylabel(ylabel_int, fontsize=12)
    ax_sup.set_title("Interpolacion de Lagrange — Superpuestos", fontsize=13, fontweight='bold')
    ax_sup.legend(loc='best', fontsize=10)
    ax_sup.grid(show_grid, linestyle=':', alpha=0.5)
    st.pyplot(fig_sup, use_container_width=True)

    st.markdown("---")

    # ── Gráfica  Error relativo 
    st.subheader("Error Relativo ")

    fig_err, ax_err = plt.subplots(figsize=(12, 5))

    estilos = [
        (err_g1, 'blue',   'o', '-',  'Lineal'),
        (err_g2, 'green',  's', '--', 'Cuadrática'),
        (err_g3, 'orange', '^', '-.', 'Cúbica'),
        (err_g4, 'red',    'x', ':',  'Cuartica'),
    ]

    for err_data, color, marker, ls, label in estilos:
        prom = err_data.mean()
        ax_err.scatter(x_int, err_data, color=color, marker=marker, s=55, zorder=4)
        ax_err.plot(x_int, err_data, color=color, ls=ls, lw=1.5,
                    label=f'{label}  (prom: {prom:.2f}%)')

    ax_err.set_xlabel(xlabel_int, fontsize=12)
    ax_err.set_ylabel("Error Relativo (%)", fontsize=12)
    ax_err.set_title("Error Relativo ", fontsize=13, fontweight='bold')
    ax_err.legend(loc='upper left', fontsize=9)
    ax_err.grid(show_grid, linestyle=':', alpha=0.5)
    st.pyplot(fig_err, use_container_width=True)

    st.markdown("---")

    # Tabla resumen 
    st.subheader("Tabla Resumen de Estadisticos de Error")
    promedios    = [err_g1.mean(), err_g2.mean(), err_g3.mean(), err_g4.mean()]
    desviaciones = [err_g1.std(),  err_g2.std(),  err_g3.std(),  err_g4.std()]
    df_errores = pd.DataFrame({
        "Grado": ["1 (Lineal)", "2 (Cuadratica)", "3 (Cubica)", "4 (Cuartica)"],
        "Error Relativo Promedio (%)": [f"{v:.4f}" for v in promedios],
        "Desviacion Estandar (%)":     [f"{v:.4f}" for v in desviaciones]
    }).set_index("Grado")
    st.dataframe(df_errores, use_container_width=True)