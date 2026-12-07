# -*- coding: utf-8 -*-
"""
@author: m.valverder.2021

TMM LOCAL - SUBMODELO RAFS (7 NODOS)

Modelo térmico local del RAFS activo con acoplamiento secuencial desde el GTM.
El script lee las condiciones de frontera exportadas por el modelo global,
resuelve la respuesta local del RAFS.

"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import interp1d


# =============================================================================
# 1. CONFIGURACIÓN GENERAL
# =============================================================================

print("Inicializando Modelo Térmico Local del RAFS...")

# Solo se usa para mensajes, nombres de archivo o identificación manual del caso.

CASE_MODE = "HOT_EOL"
CASE_LABEL = CASE_MODE.replace("_", " ")

# Periodo orbital de referencia del GTM.
PERIOD = 11 * 3600 + 58 * 60

# Activar si se desea guardar las figuras automáticamente.
SAVE_FIGURES = False
OUTPUT_DIR = "fig_ltm"


def save_or_show(fig, filename):
    """Guarda la figura si SAVE_FIGURES=True y la muestra en pantalla."""
    if SAVE_FIGURES:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        fig.savefig(
            os.path.join(OUTPUT_DIR, filename),
            dpi=300,
            bbox_inches="tight"
        )
    plt.show()


# =============================================================================
# 2. CARGA DE CONDICIONES DE FRONTERA DINÁMICAS
# =============================================================================

if os.path.exists("condiciones_frontera.npz"):
    datos = np.load("condiciones_frontera.npz")
    t_global = datos["tiempo"]
    T_bandeja_global = datos["T_bandeja"]
    T_cavidad_global = (
        datos["T_cavidad"] if "T_cavidad" in datos else T_bandeja_global - 5.0
    )
    T_radiador_global = (
        datos["T_radiador"] if "T_radiador" in datos else T_bandeja_global - 15.0
    )
    print("-> Archivo de fronteras cargado correctamente.")
else:
    raise FileNotFoundError(
        "No se encontró 'condiciones_frontera.npz'. "
        "Ejecute primero el modelo global."
    )

# Funciones continuas para las fronteras del acoplamiento GTM -> LTM.
f_T_bandeja = interp1d(
    t_global, T_bandeja_global, kind="linear", fill_value="extrapolate"
)
f_T_cavidad = interp1d(
    t_global, T_cavidad_global, kind="linear", fill_value="extrapolate"
)
f_T_sink = interp1d(
    t_global, T_radiador_global, kind="linear", fill_value="extrapolate"
)


# =============================================================================
# 3. CONFIGURACIÓN DEL DISEÑO TÉRMICO LOCAL
# =============================================================================

SIGMA = 5.670374419e-8

# Ruta pasiva hacia radiador.
THERMAL_STRAP_ENABLED = True
G_STRAP = 1.7                  # Conductancia del strap térmico [W/K]

# Propiedades de la carcasa y de la interfaz con la bandeja.
EPS_BOX = 0.85                 # Emisividad de la carcasa
H_BASE = 20.0                  # Conductancia superficial equivalente [W/m²K]
A_BASE = 0.02                  # Área de contacto base [m²]

# Parámetros del calefactor.
HEATER_ENABLED = True
T_SETPOINT = 20.0 + 273.15     # Consigna en el núcleo RAFS [K]
Q_HEATER_MAX = 16.0            # Potencia máxima disponible [W]
K_P = 100.0                    # Ganancia proporcional [W/K]


# =============================================================================
# 4. TOPOLOGÍA DEL RAFS (7 NODOS)
# =============================================================================

class LocalNode:
    def __init__(self, nid, name, mass, cp, q_dis, eps=0.0, area=0.0):
        self.id = nid
        self.name = name
        self.capacitance = mass * cp
        self.q_dis = q_dis
        self.eps = eps
        self.area = area


nodes = [
    LocalNode(1, "Base de aluminio",        0.5, 900,  0.0),
    LocalNode(2, "Carcasa",                 0.8, 900,  0.0, eps=EPS_BOX, area=0.05),
    LocalNode(3, "PCB y electrónica",       0.6, 750, 10.0),
    LocalNode(4, "Convertidor DC/DC",       0.4, 750,  5.0),
    LocalNode(5, "Filtro RF",               0.3, 800,  2.0),
    LocalNode(6, "Núcleo RAFS",             0.5, 800,  8.0),
    LocalNode(7, "Blindaje magnético",      0.2, 460,  0.0),
]

G_int = np.zeros((7, 7))


def add_path(n1, n2, g_val):
    G_int[n1 - 1, n2 - 1] = G_int[n2 - 1, n1 - 1] = g_val


add_path(3, 1, 5.0)    # PCB - Base
add_path(4, 1, 4.0)    # DC/DC - Base
add_path(5, 2, 3.0)    # Filtro RF - Carcasa
add_path(6, 7, 8.0)    # Núcleo - Blindaje
add_path(7, 1, 2.0)    # Blindaje - Base
add_path(1, 2, 10.0)   # Base - Carcasa
add_path(3, 4, 1.5)    # PCB - DC/DC
add_path(3, 6, 2.0)    # PCB - Núcleo


# =============================================================================
# 5. SOLVER DEL MODELO LOCAL
# =============================================================================

def heater_power_from_core_temperature(T_core):
    """Ley proporcional saturada del calefactor."""
    if not HEATER_ENABLED:
        return 0.0

    error_T = T_SETPOINT - T_core
    return max(0.0, min(Q_HEATER_MAX, K_P * error_T))


def local_derivatives(t, T):
    dTdt = np.zeros(7)

    # Condiciones de frontera procedentes del GTM.
    T_bandeja_actual = f_T_bandeja(t)
    T_cavidad_actual = f_T_cavidad(t)
    T_sink_actual = f_T_sink(t)

    # Sensor en el núcleo RAFS.
    q_heater = heater_power_from_core_temperature(T[5])

    for i in range(7):
        node = nodes[i]
        Q_net = node.q_dis

        # El calefactor se aplica a la carcasa.
        if node.id == 2:
            Q_net += q_heater

        # Intercambios conductivos internos.
        for j in range(7):
            if i != j:
                Q_net -= G_int[i, j] * (T[i] - T[j])

        # Intercambios con la plataforma.
        if node.id == 1:
            # Conducción base-bandeja.
            G_base_sat = 1.0 / (
                1.0 / (H_BASE * A_BASE) + 0.05 / (167.0 * A_BASE)
            )
            Q_net -= G_base_sat * (T[i] - T_bandeja_actual)

            # Strap térmico base-radiador.
            if THERMAL_STRAP_ENABLED:
                Q_net -= G_STRAP * (T[i] - T_sink_actual)

        elif node.id == 2:
            # Radiación carcasa-cavidad.
            Q_net -= (
                SIGMA
                * node.eps
                * node.area
                * (T[i] ** 4 - T_cavidad_actual ** 4)
            )

        dTdt[i] = Q_net / node.capacitance

    return dTdt


t_span = (t_global[0], t_global[-1])

print(f"Ejecutando simulación local acoplada ({t_span[1] / 3600:.1f} h)...")

sol = solve_ivp(
    local_derivatives,
    t_span,
    [293.15] * 7,
    method="Radau",
    t_eval=t_global,
    rtol=1e-5,
    atol=1e-7,
)

if not sol.success:
    raise RuntimeError(f"Fallo en la integración del LTM: {sol.message}")


# =============================================================================
# 6. POSTPROCESO Y VENTANA FINAL
# =============================================================================

T_celsius = sol.y - 273.15
time_hours = sol.t / 3600

# Última órbita simulada.
idx_final = np.searchsorted(sol.t, sol.t[-1] - PERIOD)

t_final = sol.t[idx_final:]
theta_final_deg = (t_final - t_final[0]) / PERIOD * 360.0
theta_final_deg = np.clip(theta_final_deg, 0.0, 360.0)

T_final_celsius = T_celsius[:, idx_final:]

T_nucleo_final = T_final_celsius[5, :]
T_carcasa_final = T_final_celsius[1, :]

# Reconstrucción de la potencia instantánea del calefactor.
T_nucleo_k = sol.y[5]
q_heater_array = np.array([
    heater_power_from_core_temperature(T_nuc)
    for T_nuc in T_nucleo_k
])

q_heater_final = q_heater_array[idx_final:]

potencia_media_heater = np.mean(q_heater_final)
potencia_maxima_heater = np.max(q_heater_final)
delta_T_core_pp = np.ptp(T_nucleo_final)

print("\n" + "=" * 45)
print("  INFORME LOCAL RAFS")
print("=" * 45)
print(
    "Configuración: "
    f"{'strap térmico en base + calefactor en carcasa' if THERMAL_STRAP_ENABLED else 'aislamiento pasivo'}"
)
print(f"Temperatura máxima del núcleo: {np.max(T_nucleo_final):.2f} °C")
print(f"Temperatura mínima del núcleo: {np.min(T_nucleo_final):.2f} °C")
print(f"Variación pico a pico del núcleo: {delta_T_core_pp:.4f} K")
print("-" * 45)
print(f"Potencia media del calefactor:  {potencia_media_heater:.2f} W")
print(f"Potencia máxima del calefactor: {potencia_maxima_heater:.2f} W")

if np.max(T_nucleo_final) < 45.0 and delta_T_core_pp < 0.2:
    print("Diagnóstico: cumple los criterios térmicos locales adoptados.")
elif np.max(T_nucleo_final) < 45.0:
    print("Diagnóstico: cumple límite térmico, con variación térmica apreciable.")
else:
    print("Diagnóstico: no cumple el límite térmico local adoptado.")

if potencia_maxima_heater >= Q_HEATER_MAX:
    print("Aviso: el calefactor alcanza la potencia máxima disponible.")
print("=" * 45 + "\n")


# =============================================================================
# 7. FIGURA PARA CAPÍTULO 9:
#    TEMPERATURA DEL NÚCLEO RAFS Y POTENCIA DEL CALEFACTOR
# =============================================================================

fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=(8.8, 5.6),
    gridspec_kw={"height_ratios": [2.2, 1]},
    sharex=True,
)

# Panel superior: temperatura del núcleo.
ax1.plot(
    theta_final_deg,
    T_nucleo_final,
    color="tab:red",
    linewidth=2.4,
    label="Núcleo RAFS",
)

ax1.axhline(
    T_SETPOINT - 273.15,
    color="black",
    linestyle="--",
    linewidth=1.4,
    label="Consigna 20 °C",
)

# Escala vertical ajustada a la señal y a la consigna.
y_min = min(np.min(T_nucleo_final), T_SETPOINT - 273.15)
y_max = max(np.max(T_nucleo_final), T_SETPOINT - 273.15)
y_pad = max(0.02, 0.20 * (y_max - y_min + 1e-9))
ax1.set_ylim(y_min - y_pad, y_max + y_pad)

ax1.set_ylabel("Temperatura del núcleo [°C]")
ax1.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.45)
ax1.legend(loc="best", frameon=False, fontsize=9)

# Panel inferior: potencia del calefactor.
ax2.plot(
    theta_final_deg,
    q_heater_final,
    color="tab:blue",
    linewidth=2.0,
    label="Potencia del calefactor",
)

ax2.axhline(
    potencia_media_heater,
    color="black",
    linestyle="--",
    linewidth=1.2,
    label=f"Media {potencia_media_heater:.2f} W",
)

heater_upper = max(
    0.10,
    potencia_maxima_heater * 1.20,
    potencia_media_heater * 1.20,
)
ax2.set_ylim(0.0, heater_upper)

ax2.set_xlabel("Posición orbital [°]")
ax2.set_ylabel("Potencia [W]")
ax2.set_xlim(0.0, 360.0)
ax2.set_xticks(np.arange(0, 361, 45))
ax2.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.45)
ax2.legend(loc="best", frameon=False, fontsize=9)

# Se evita título interno para no duplicar información con el pie de figura.
fig.subplots_adjust(
    left=0.11,
    right=0.97,
    top=0.97,
    bottom=0.13,
    hspace=0.12,
)

save_or_show(fig, f"{CASE_MODE.lower()}_rafs_temperatura_calefactor.png")


# =============================================================================
# 8. SENSIBILIDAD TÉRMICA Y PSEUDODISTANCIA EQUIVALENTE GNSS
# =============================================================================
# Se mantiene el cálculo numérico, pero no se genera figura adicional. En la
# memoria estos resultados se presentan mediante tabla.

print("Generando análisis térmico--frecuencial y pseudodistancia equivalente...")

C_LIGHT = 299_792_458.0  # Velocidad de la luz [m/s]

t_gnss = sol.t[idx_final:]              # Tiempo [s], última órbita
T_core_gnss = sol.y[5, idx_final:]      # Temperatura del núcleo [K]

# Se elimina el valor medio para estudiar la perturbación térmica residual.
delta_T_core = T_core_gnss - np.mean(T_core_gnss)

kT_values = {
    1e-13: r"$k_T = 10^{-13}~\mathrm{K^{-1}}$",
    1e-12: r"$k_T = 10^{-12}~\mathrm{K^{-1}}$",
    1e-11: r"$k_T = 10^{-11}~\mathrm{K^{-1}}$",
}

print("\n" + "=" * 60)
print(" SENSIBILIDAD TÉRMICA--PSEUDODISTANCIA GNSS")
print("=" * 60)
print(f"Variación pico a pico del núcleo analizada: {np.ptp(delta_T_core):.4f} K")

for k_T, etiqueta in kT_values.items():
    y_frac = k_T * delta_T_core

    # Error temporal acumulado: Δt = ∫ (Δf/f) dt
    delta_t_clock = cumulative_trapezoid(
        y_frac,
        t_gnss,
        initial=0.0,
    )

    # Pseudodistancia equivalente: Δrho = c · Δt
    delta_rho = C_LIGHT * delta_t_clock

    print(f"{etiqueta}")
    print(f"  Máximo |Δf/f|: {np.max(np.abs(y_frac)):.3e}")
    print(f"  Máximo |Δt|:   {np.max(np.abs(delta_t_clock)):.3e} s")
    print(f"  Máximo |Δρ|:   {np.max(np.abs(delta_rho)):.3e} m")

print("=" * 60)
