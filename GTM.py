# -*- coding: utf-8 -*-
"""


@author: MarioVRZ
"""

"""
TMM GLOBAL - SATÉLITE DE NAVEGACIÓN MEO (21 NODOS)
Modelo Depurado: Radiator Sizing, MLI Efectivo y Radiación de Cavidad Completa.
Modificaciones MEO Integradas: Solver Radau, Penumbra Suavizada y View Factors Corregidos.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# =============================================================================
# 1. CONSTANTES FÍSICAS Y CONFIGURACIÓN DEL CASO DE DISEÑO (BOL/EOL)
# =============================================================================
SIGMA = 5.670374419e-8  # Stefan-Boltzmann [W/m^2 K^4]
EARTH_IR = 238.0        # Radiación Infrarroja Terrestre [W/m^2]
ALBEDO_FACTOR = 0.30    # Coeficiente de Albedo Terrestre
T_SPACE = 3.0           # Temperatura del espacio profundo [K]

# Órbita MEO (Aprox 12h)
PERIOD = 11*3600 + 58*60 
OMEGA = 2 * np.pi / PERIOD

# Fracción equivalente de exposición solar directa sobre la región OSR activa.
# Representa de forma agregada proyección, tolerancia de actitud y eficacia finita
# del apantallamiento. Solo se activa en el caso HOT_EOL para el radiador Norte.
RADIATOR_SOLAR_MU = {5: 0.0, 6: 0.0}

# --- SELECTOR DE CASO DE DISEÑO (Descomentar el deseado) ---
CASE_MODE = "COLD_BOL"
#CASE_MODE = "HOT_EOL"
CASE_LABEL = CASE_MODE.replace("_", " ")

if CASE_MODE == "COLD_BOL":
    print(">>> INICIANDO GTM: CASO FRÍO (Principio de Vida - BOL) <<<")
    S0 = 1322.0              # Sol en el Afelio (Mínimo flujo solar)
    ECLIPSE_FRACTION = 0.10  # Eclipse máximo (Beta angle = 0º)
    A_OSR_EFF = 0.08         # Radiador prístino (Sin daño por radiación)
    E_OSR_EFF = 0.80
  # Q_HEATER_ESTIMADO = 5 %4.150 para kp = 50, 4.27  Vatios extra del parche (calculados en el local)
 # Q_HEATER_TANK = 2 
  
    Q_HEATER_ESTIMADO = 4.27
    Q_HEATER_TANK = 2
    
elif CASE_MODE == "HOT_EOL":
    print(">>> INICIANDO GTM: CASO CALIENTE (Fin de Vida - EOL) <<<")
    S0 = 1414.0              # Sol en el Perihelio (Máximo flujo solar)
    ECLIPSE_FRACTION = 0.0   # Iluminación perpetua (Beta angle alto, sin sombra)
    A_OSR_EFF = 0.25         # Radiador DEGRADADO por 12 años de cinturones de Van Allen
    E_OSR_EFF = 0.80
    # Valor provisional: recalibrar tras ejecutar el LTM con la nueva frontera térmica.
    Q_HEATER_ESTIMADO = 0.05
    Q_HEATER_TANK = 2

    # Exposición solar residual equivalente sobre el OSR del radiador Norte.
    # mu = 0.05 añade aproximadamente 10.6 W con A_OSR=0.6 m², alpha=0.25 y S0=1414 W/m².
    RADIATOR_SOLAR_MU[5] = 0.05
    RADIATOR_SOLAR_MU[6] = 0.00

if any(mu > 0.0 for mu in RADIATOR_SOLAR_MU.values()):
    print(">>> EXPOSICIÓN SOLAR RESIDUAL ACTIVA: "
          f"mu_RadN={RADIATOR_SOLAR_MU[5]:.3f}, "
          f"mu_RadS={RADIATOR_SOLAR_MU[6]:.3f} <<<")

# Propiedades Materiales Base y MLI
CP_AL = 960.0           
K_AL = 167.0            
A_MLI, E_MLI = 0.01, 0.03


def solar_direct_load(node, solar_inc_face):
    """Carga solar directa absorbida por una superficie externa.

    Para paneles y toberas se emplea la incidencia orbital calculada. En los
    radiadores, la carga se aplica exclusivamente al área OSR activa mediante
    una fracción equivalente de exposición residual ``mu``. Esta aproximación
    es deliberadamente paramétrica y no sustituye un análisis geométrico de
    visibilidad solar o ray tracing.
    """
    if "Radiador" in node.name:
        mu_rad = RADIATOR_SOLAR_MU.get(node.id, 0.0)
        return node.area_ext_activa * node.alpha * S0 * mu_rad

    return node.area * node.alpha * S0 * solar_inc_face


# =============================================================================
# 2. CLASES DEL MODELO
# =============================================================================

class Node:
    def __init__(self, nid, name, mass, cp, alpha, epsilon, area, q_nom, q_ecl, is_ext=False, T0 = 293.15, area_ext_activa=None):
        self.id = nid
        self.name = name
        self.mass = mass              # Masa física [kg]
        self.capacitance = mass * cp  # Inercia térmica [J/K]
        self.alpha = alpha
        self.epsilon = epsilon
        self.area = area              # Área estructural expuesta [m^2]
        self.q_nominal = q_nom        # Disipación en modo día [W]
        self.q_eclipse = q_ecl        # Disipación en modo eclipse [W]
        self.is_ext = is_ext          # ¿Es panel externo/radiador?
        self.T_initial = T0       # 20°C inicial

        # Si no especificamos área externa activa, usa el área total del panel
        self.area_ext_activa = area_ext_activa if area_ext_activa is not None else area
class ThermalModel:
    def __init__(self, nodes):
        self.nodes = nodes
        self.n = len(nodes)
        self.GL = np.zeros((self.n, self.n)) 
        self.GR = np.zeros((self.n, self.n)) 
        self.map = {node.id: i for i, node in enumerate(nodes)}

    def add_conductor(self, id1, id2, L, A_cross, k=K_AL, h_contact=400):
        i, j = self.map[id1], self.map[id2]
        R_mat = L / (k * A_cross) if (k * A_cross) > 0 else 1e9
        R_cont = 1 / (h_contact * A_cross) if (h_contact * A_cross) > 0 else 1e9
        G_total = 1 / (R_mat + R_cont)
        self.GL[i, j] += G_total
        self.GL[j, i] += G_total

    def add_radiation(self, id1, id2, view_factor, area1, epsilon_eff):
        i, j = self.map[id1], self.map[id2]
        G_rad = area1 * view_factor * epsilon_eff * SIGMA 
        self.GR[i, j] += G_rad
        self.GR[j, i] += G_rad

    def get_solar_incidence(self, t, phase_shift=0.0):
        # Ángulo orbital absoluto de la nave respecto a la Tierra
        theta_orb = np.mod(OMEGA * t, 2*np.pi)
        
        # 1. GEOMETRÍA DE INCIDENCIA (Depende de qué cara estemos calculando)
        theta_face = np.mod(theta_orb + phase_shift, 2*np.pi)
        incidence_factor = max(0.0, np.cos(theta_face))
        
        # --- NUEVO: Salida rápida si la órbita no tiene eclipses ---
        if ECLIPSE_FRACTION <= 0.0:
            return incidence_factor, False
        
        # 2. FACTOR DE ECLIPSE (Afecta a todo el satélite por igual, depende de theta_orb)
        eclipse_center = np.pi 
        eclipse_half_width = np.pi * ECLIPSE_FRACTION
        penumbra_width = np.deg2rad(2.0) 
        
        umbra_start = eclipse_center - eclipse_half_width + penumbra_width/2
        umbra_end   = eclipse_center + eclipse_half_width - penumbra_width/2
        penumbra_start = umbra_start - penumbra_width
        penumbra_end   = umbra_end + penumbra_width
        
        shadow_factor = 1.0 
        in_eclipse_logical = False
        
        if umbra_start <= theta_orb <= umbra_end:
            shadow_factor = 0.0 # Umbra total
            in_eclipse_logical = True
        elif penumbra_start < theta_orb < umbra_start:
            local_phase = np.pi * (theta_orb - penumbra_start) / penumbra_width
            shadow_factor = 0.5 * (1.0 + np.cos(local_phase))
            in_eclipse_logical = shadow_factor < 0.5
        elif umbra_end < theta_orb < penumbra_end:
            local_phase = np.pi * (theta_orb - umbra_end) / penumbra_width
            shadow_factor = 0.5 * (1.0 - np.cos(local_phase))
            in_eclipse_logical = shadow_factor < 0.5
            
        return incidence_factor * shadow_factor, in_eclipse_logical



    def compute_derivative(self, t, T):
        dTdt = np.zeros(self.n)
        # Obtenemos solo el booleano del eclipse (con phase=0) para los equipos internos
        _, in_eclipse_global = self.get_solar_incidence(t, 0.0)
        
        for i, node in enumerate(self.nodes):
            Q_net = node.q_eclipse if in_eclipse_global else node.q_nominal
            
            if node.is_ext:
                # Determinar el desfase geométrico (Caras del cubo)
                if "Nadir" in node.name:
                    phase_shift = np.pi 
                elif "Zenit" in node.name:
                    phase_shift = 0.0          # 180 grados (Cara opuesta)
                elif "+X" in node.name:
                    phase_shift = np.pi / 2      # 90 grados
                elif "-X" in node.name:
                    phase_shift = -np.pi / 2     # -90 grados
                else:
                    phase_shift = 0.0            # Radiadores y superficies sin desfase específico
                    
                # Calculamos el impacto solar ESPECÍFICO para esta cara (con su phase_shift)
                solar_inc_face, _ = self.get_solar_incidence(t, phase_shift)
                
                # Factor de visión de la Tierra según orientación de la superficie.
                if "Nadir" in node.name:
                    vf_earth = 0.058       # Cara orientada hacia la Tierra
                elif "Radiador" in node.name:
                    vf_earth = 0.010       # Radiadores: exposición terrestre reducida
                elif "Toberas" in node.name or "+X" in node.name or "-X" in node.name:
                    vf_earth = 0.003       # Superficies laterales: vista parcial del disco terrestre
                else:
                    vf_earth = 0.0

                # Para los radiadores, el área sometida a IR y albedo es el área OSR activa.
                # En el resto de nodos externos se emplea el área geométrica total del nodo.
                area_ambiental = (node.area_ext_activa if "Radiador" in node.name
                                  else node.area)

                Q_ir = area_ambiental * node.epsilon * EARTH_IR * vf_earth
                # Carga solar directa coherente para paneles/toberas y radiadores.
                Q_sol = solar_direct_load(node, solar_inc_face)

                # El albedo solo existe cuando la Tierra está iluminada.
                solar_inc_global, _ = self.get_solar_incidence(t, 0.0)
                Q_alb = (area_ambiental * node.alpha * S0 * ALBEDO_FACTOR
                         * vf_earth * solar_inc_global)
                
                Q_net += (Q_sol + Q_alb + Q_ir)
                
                # Radiación al espacio exterior
                Q_net -= SIGMA * node.epsilon * node.area_ext_activa * (T[i]**4 - T_SPACE**4)
            
                
            # Intercambios Internos
            Q_cond = 0.0
            Q_rad_int = 0.0
            for j in range(self.n):
                Q_cond += self.GL[i, j] * (T[i] - T[j])
                Q_rad_int += self.GR[i, j] * (T[i]**4 - T[j]**4) 
            
            Q_net = Q_net - Q_cond - Q_rad_int
            dTdt[i] = Q_net / node.capacitance

        return dTdt

# =============================================================================
# 3. DEFINICIÓN DE LA ARQUITECTURA (21 NODOS)
# =============================================================================



nodes_list = [
    
    # --- ESTRUCTURA ---
    Node(1, "Panel Nadir (+Z)",   40, CP_AL, A_MLI, E_MLI, 1.32, 0, 0, True, T0 = 263.15),
    Node(2, "Panel Zenit (-Z)",   40, CP_AL, A_MLI, E_MLI, 1.32, 0, 0, True, T0 = 263.15),
    Node(3, "Panel Lat (+X)",     50, CP_AL, A_MLI, E_MLI, 2.75, 0, 0, True, T0 = 263.15),
    Node(4, "Panel Lat (-X)",     50, CP_AL, A_MLI, E_MLI, 2.75, 0, 0, True, T0 = 263.15),
    
    Node(5, "Radiador N (+Y)",    30, CP_AL, A_OSR_EFF, E_OSR_EFF, 3.00, 0, 0, True, T0 = 253.15, area_ext_activa = 0.6),
    Node(6, "Radiador S (-Y)",    30, CP_AL, A_OSR_EFF, E_OSR_EFF, 3.00, 0, 0, True, T0 = 253.15, area_ext_activa = 0.6),
    Node(7, "Bandeja Interna",   100, CP_AL, 0,     0,     3.00, 0, 0, False, T0 = 263.15),
    
    # --- PAYLOAD ---
    Node(8,  "RAFS 1 (Activo)",  3.3, 794.0, 0, 0.85, 0.05, 25.0 + Q_HEATER_ESTIMADO, 25.0 + Q_HEATER_ESTIMADO, False),
    Node(9,  "RAFS 2 (Reserva)", 3.3, 794.0, 0, 0.85, 0.05,  0,  0, False),
    Node(10, "PHM (Máser)",     18.0, 900, 0, 0.8, 0.20, 40, 40, False),
    Node(11, "NSGU",            10.0, 900, 0, 0.8, 0.10, 25, 25, False),
    
    # --- COMUNICACIONES ---
    Node(12, "SSPA Norte",      15.0, 900, 0, 0, 0, 90, 90, False), 
    Node(13, "SSPA Sur",        15.0, 900, 0, 0, 0, 90, 90, False),
    Node(14, "TT&C",             5.0, 900, 0, 0.8, 0.05, 15, 15, False),
    
    # --- PLATAFORMA ---
    Node(15, "PCDU (Potencia)", 20.0, 900, 0, 0.8, 0.15, 25, 25, False),
    Node(16, "OBC (Ordenador)", 10.0, 900, 0, 0.8, 0.10, 15, 15, False),
    Node(17, "Ruedas Reacción", 15.0, 900, 0, 0.8, 0.15,  5,  5, False),
    Node(18, "Sensores AOCS",    5.0, 900, 0, 0.8, 0.05, 10, 10, False),
    Node(19, "Baterías",        50.0, 1000, 0, 0.1, 0.0, 10, 20, False),
    
    # --- PROPULSIÓN ---
    Node(20, "Tanque Prop",    200.0, 1200, 0, 0.05, 1.5, 0 + Q_HEATER_TANK, 0 + Q_HEATER_TANK, False, T0 = 283.15), 
    Node(21, "Toberas AOCS (+X)",     5.0,  500, 0.5, 0.8, 0.05, 0, 0, True, T0 = 223.15) 
]

model = ThermalModel(nodes_list)

# =============================================================================
# 4. CONEXIONES NODALES (GL y GR)
# =============================================================================

for i in [5, 6, 3, 4]:
    model.add_conductor(1, i, L=1.2, A_cross=0.005)
    model.add_conductor(2, i, L=1.2, A_cross=0.005)
model.add_conductor(7, 5, L=0.5, A_cross=0.1) 
model.add_conductor(7, 6, L=0.5, A_cross=0.1) 

model.add_conductor(12, 5, L=0.01, A_cross=0.3, h_contact=1500) 
model.add_conductor(13, 6, L=0.01, A_cross=0.3, h_contact=1500) 
model.add_conductor(19, 2, L=0.05, A_cross=0.15, h_contact=50)                
model.add_conductor(21, 3, L=0.05, A_cross=0.005, h_contact=10) 

for eq_id in [11, 14, 15, 16, 17, 18]:
    model.add_conductor(eq_id, 7, L=0.02, A_cross=0.05, h_contact=400)

model.add_conductor(8,  7, L=0.05, A_cross=0.02, h_contact=20)

# EN EL MODELO GLOBAL (GTM)
# Justo debajo de donde conectas el Nodo 8 a la bandeja (Nodo 7), añade la strap térmico:
idx_reloj = model.map[8]
idx_radiador = model.map[5]
G_STRAP_EQUIVALENTE = 1.7
model.GL[idx_reloj, idx_radiador] += G_STRAP_EQUIVALENTE
model.GL[idx_radiador, idx_reloj] += G_STRAP_EQUIVALENTE

model.add_conductor(9,  7, L=0.05, A_cross=0.005, h_contact=20)
model.add_conductor(10, 7, L=0.05, A_cross=0.010, h_contact=400)


# Soportes estructurales del tanque (Struts de Titanio hacia la bandeja central)
# L = 0.2 m (largo), A_cross = 0.001 m^2 (área transversal pequeña), k = 7.0 W/mK (Titanio)
model.add_conductor(20, 7, L=0.2, A_cross=0.001, k=7.0, h_contact=100)



# Superficies que forman la cavidad térmica equivalente:
# paneles 1–4, radiadores 5–6 y bandeja 7
paredes_cavidad = range(1, 8)

area_total_interior = sum(
    model.nodes[model.map[nid]].area
    for nid in paredes_cavidad
)

# Equipos internos que intercambian radiación con la cavidad
equipos_rad = [8, 9, 10, 11, 14, 15, 16, 17, 18, 20]

for eq_id in equipos_rad:
    equipo = model.nodes[model.map[eq_id]]

    for pared_id in paredes_cavidad:
        pared = model.nodes[model.map[pared_id]]

        # Aproximación box-in-box:
        # el factor de visión se reparte según el área de cada pared
        f_view = pared.area / area_total_interior

        model.add_radiation(
            eq_id,
            pared_id,
            view_factor=f_view,
            area1=equipo.area,
            epsilon_eff=equipo.epsilon
        )
        
print("Red nodal ensamblada con éxito.")

# =============================================================================
# 5. SOLVER NUMÉRICO AVANZADO (RADAU)
# =============================================================================
NUM_ORBITAS = 30
t_span = (0, NUM_ORBITAS * PERIOD)

# Aumentamos el número de puntos a 4000 para no perder resolución en los eclipses
#t_eval = np.linspace(0, t_span[1], 4000) 

PUNTOS_POR_ORBITA = 400
t_eval = np.linspace(
    0,
    t_span[1],
    NUM_ORBITAS * PUNTOS_POR_ORBITA + 1
)

T_init = [n.T_initial for n in model.nodes]

print(f"Iniciando integración orbital ({t_span[1]/3600:.1f} horas)...")
# CORRECCIÓN: Uso de método 'Radau' para sistemas stiff con alta radiación T^4
sol = solve_ivp(model.compute_derivative, t_span, T_init, method='Radau', t_eval=t_eval, rtol=1e-5, atol=1e-7)

# =============================================================================
# EXPORTACIÓN DE DATOS PARA SUB-MODELADO LOCAL (ACTUALIZADO)
# =============================================================================
# 1. Suelo (Conducción)
T_bandeja_k = sol.y[model.map[7]] 

# 2. Entorno Radiativo (Promedio de los paneles Nadir, Zenit y Laterales)
T_cavidad_k = np.mean([sol.y[model.map[1]], sol.y[model.map[2]], 
                       sol.y[model.map[3]], sol.y[model.map[4]]], axis=0)

# 3. Sumidero de la strap térmico (Radiador Norte)
T_radiador_k = sol.y[model.map[5]] 

# Guardamos las TRES condiciones de frontera dinámicas en el archivo binario
np.savez('condiciones_frontera.npz', tiempo=sol.t, 
         T_bandeja=T_bandeja_k, T_cavidad=T_cavidad_k, T_radiador=T_radiador_k)
         
print("Condiciones de frontera dinámicas (Bandeja, Cavidad, Radiador) exportadas con éxito.")


# =============================================================================
# 6. VENTANA FINAL DE ANÁLISIS Y DIAGNÓSTICO DE REPETIBILIDAD ORBITAL
# =============================================================================
T_global_celsius = sol.y - 273.15
time_hours = sol.t / 3600

# -----------------------------------------------------------------------------
# DIAGNÓSTICO DE REPETIBILIDAD ORBITAL
# -----------------------------------------------------------------------------
# Se compara la última órbita con la anterior mediante interpolación. Este bloque
# es exclusivamente diagnóstico: no modifica la integración ni impone un criterio
# adicional de parada. Permite cuantificar la deriva residual entre ciclos.
t_last_check_mask = sol.t >= (sol.t[-1] - PERIOD)
t_last_check = sol.t[t_last_check_mask]
T_last_check = sol.y[:, t_last_check_mask]

T_prev_orbit = np.vstack([
    np.interp(t_last_check - PERIOD, sol.t, sol.y[i])
    for i in range(model.n)
])

delta_orbital = np.max(np.abs(T_last_check - T_prev_orbit), axis=1)
idx_delta_max = int(np.argmax(delta_orbital))

print("\n" + "="*50)
print(" DIAGNÓSTICO DE REPETIBILIDAD ORBITAL")
print("="*50)
for i, nodo in enumerate(model.nodes):
    print(f"{nodo.name:25s}: ΔT_órbita = {delta_orbital[i]:.3f} K")
print(f"\nMáxima desviación entre órbitas consecutivas: "
      f"{delta_orbital[idx_delta_max]:.3f} K "
      f"({model.nodes[idx_delta_max].name})")

# Seleccionar las últimas 2 órbitas simuladas para la evaluación de extremos térmicos
horas_descarte = (NUM_ORBITAS - 2) * (PERIOD / 3600)
idx_estable = np.searchsorted(time_hours, horas_descarte)

time_estable = time_hours[idx_estable:]
T_estable_celsius = T_global_celsius[:, idx_estable:]

total_mass = sum(n.mass for n in model.nodes)
total_q_nom = sum(n.q_nominal for n in model.nodes)
total_q_ecl = sum(n.q_eclipse for n in model.nodes)

print("\n" + "="*50)
print("      SANITY CHECKS (PRESUPUESTOS)")
print("="*50)
print(f"Masa Total:       {total_mass:.1f} kg  (Target: ~720 kg)")
print(f"Potencia Nominal: {total_q_nom:.1f} W    (Target: 350 W)")
print(f"Potencia Eclipse: {total_q_ecl:.1f} W    (Target: 200 W)")

# =============================================================================
# MATRIZ DE CUMPLIMIENTO GLOBAL (VENTANA FINAL DE ANÁLISIS)
# =============================================================================
print("\n" + "="*50)
print(f" MATRIZ DE CUMPLIMIENTO TÉRMICO - VENTANA FINAL ({CASE_MODE})")
print("="*50)

# Equipos restrictivos según Tabla 3.2 del TFG
# Nota de trazabilidad: los SSPAs corresponden a los nodos 12 y 13; el nodo 9
# representa el RAFS 2 de reserva y se evalúa como tal.
equipos_criticos = [
    {"id": 8,  "nombre": "RAFS 1 (Activo)",      "t_min": -10, "t_max": 45},
    {"id": 9,  "nombre": "RAFS 2 (Reserva)",     "t_min": -10, "t_max": 45},
    {"id": 10, "nombre": "PHM (Máser)",          "t_min": -10, "t_max": 45},
    {"id": 12, "nombre": "SSPA Norte",           "t_min": -10, "t_max": 85},
    {"id": 13, "nombre": "SSPA Sur",             "t_min": -10, "t_max": 85},
    {"id": 19, "nombre": "Baterías",             "t_min":   0, "t_max": 25},
    {"id": 16, "nombre": "OBC (Ordenador)",      "t_min": -20, "t_max": 60},
    {"id": 20, "nombre": "Tanque Propulsión",    "t_min":   5, "t_max": 40}
]

for equipo in equipos_criticos:
    idx_nodo = model.map[equipo["id"]]
    temp_min = np.min(T_estable_celsius[idx_nodo, :])
    temp_max = np.max(T_estable_celsius[idx_nodo, :])
    
    margen_frio = temp_min - equipo["t_min"]
    margen_caliente = equipo["t_max"] - temp_max
    estado = "✅ CUMPLE" if (margen_caliente >= 0 and margen_frio >= 0) else "❌ ALERTA"
    
    print(f"[{equipo['nombre'].upper()}]")
    print(f"  Operativo       : {temp_min:.1f} °C a {temp_max:.1f} °C")
    print(f"  Límite Diseño   : {equipo['t_min']} °C a {equipo['t_max']} °C")
    print(f"  Margen Frío     : {margen_frio:.1f} °C")
    print(f"  Margen Caliente : {margen_caliente:.1f} °C")
    print(f"  Estado          : {estado}%n")

# =============================================================================
# 7. VISUALIZACIÓN GRÁFICA (EN FUNCIÓN DE LA POSICIÓN ORBITAL)
# =============================================================================

# 7.1 EXTRACCIÓN DE LA ÚLTIMA ÓRBITA Y CONVERSIÓN A GRADOS
# Tomamos solo los datos del último periodo orbital para la representación de la última órbita simulada
t_last_orbit_mask = sol.t >= (sol.t[-1] - PERIOD)
t_last = sol.t[t_last_orbit_mask]
y_last = sol.y[:, t_last_orbit_mask]
T_last_celsius = y_last - 273.15

# Convertir el tiempo absoluto a ángulo orbital [0º a 360º]
# OMEGA = 2*pi / PERIOD. El módulo % (2*pi) asegura que esté entre 0 y 2*pi radianes
angulo_absoluto_rad = (t_last * (2 * np.pi / PERIOD)) % (2 * np.pi)
angulo_deg = np.rad2deg(angulo_absoluto_rad)

# Ordenar los arrays de 0º a 360º para que la gráfica no dibuje líneas cruzadas
sort_idx = np.argsort(angulo_deg)
angulo_deg = angulo_deg[sort_idx]
T_last_celsius = T_last_celsius[:, sort_idx]
t_last_sorted = t_last[sort_idx]

# Cálculos de geometría para pintar el eclipse y la penumbra
centro_eclipse_deg = 180.0
ancho_eclipse_deg = ECLIPSE_FRACTION * 360.0
eclipse_inicio = centro_eclipse_deg - (ancho_eclipse_deg / 2)
eclipse_fin = centro_eclipse_deg + (ancho_eclipse_deg / 2)
penumbra_deg = 2.0  # Los 2 grados de transición suave

# --- PRE-CÁLCULO DE FLUJOS PARA LAS 6 CARAS EXTERNAS ---# --- PRE-CÁLCULO DE FLUJOS PARA LAS 6 CARAS EXTERNAS ---
# Definimos la geometría orbital de las caras según lo acordado
caras_ext = [
    {"id": 1, "name": "Panel nadir",       "phase": np.pi,    "vf": 0.058, "is_rad": False, "color": "blue"},
    {"id": 2, "name": "Panel cenit",       "phase": 0.0,      "vf": 0.0,   "is_rad": False, "color": "orange"},
    {"id": 3, "name": "Panel +X",     "phase": np.pi/2,  "vf": 0.003, "is_rad": False, "color": "green"},
    {"id": 4, "name": "Panel -X",     "phase": -np.pi/2, "vf": 0.003, "is_rad": False, "color": "red"},
    {"id": 5, "name": "Radiador Norte",  "phase": 0.0,      "vf": 0.01,  "is_rad": True,  "color": "cyan"},
    {"id": 6, "name": "Radiador Sur",  "phase": 0.0,      "vf": 0.01,  "is_rad": True,  "color": "purple"}
]

flujos_caras = {}

for cara in caras_ext:
    nodo = model.nodes[model.map[cara["id"]]]
    Q_sol_arr = np.zeros(len(t_last_sorted))
    Q_alb_arr = np.zeros(len(t_last_sorted))
    Q_ir_arr = np.zeros(len(t_last_sorted))
    Q_tot_arr = np.zeros(len(t_last_sorted))

    for k, t_val in enumerate(t_last_sorted):
        # Sol directo (con el desfase de la cara)
        solar_inc_face, _ = model.get_solar_incidence(t_val, cara["phase"])
        # Iluminación terrestre para el albedo (sin desfase)
        solar_inc_global, _ = model.get_solar_incidence(t_val, 0.0)
        
        area_ambiental = nodo.area_ext_activa if cara["is_rad"] else nodo.area
        q_s = solar_direct_load(nodo, solar_inc_face)
        q_a = area_ambiental * nodo.alpha * S0 * ALBEDO_FACTOR * cara["vf"] * solar_inc_global
        q_i = area_ambiental * nodo.epsilon * EARTH_IR * cara["vf"]
        
        Q_sol_arr[k] = q_s
        Q_alb_arr[k] = q_a
        Q_ir_arr[k] = q_i
        Q_tot_arr[k] = q_s + q_a + q_i

    flujos_caras[cara["id"]] = {
        "name": cara["name"], "color": cara["color"],
        "Q_sol": Q_sol_arr, "Q_alb": Q_alb_arr, "Q_ir": Q_ir_arr, "Q_tot": Q_tot_arr
    }


# =============================================================================
# OPCIÓN B: MOSAICO DE CARAS (ANALÍTICA)
# =============================================================================# =============================================================================
# OPCIÓN B: MOSAICO DE CARAS (ANALÍTICA)
# =============================================================================
fig, axs = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
fig.suptitle("Desglose de cargas ambientales por superficie externa", fontsize=16, y=0.95)

# Aplanamos la matriz de ejes para iterar fácilmente (0 a 5)
axs_flat = axs.flatten()

for i, cara in enumerate(caras_ext):
    ax = axs_flat[i]
    datos = flujos_caras[cara["id"]]
    
    ax.plot(angulo_deg, datos["Q_sol"], label=r"$\dot{Q}_{\odot}$", color='orange', linewidth=2)
    ax.plot(angulo_deg, datos["Q_alb"], label=r"$\dot{Q}_{\mathrm{alb}}$", color='cyan', linewidth=2)
    ax.plot(angulo_deg, datos["Q_ir"],  label=r"$\dot{Q}_{\mathrm{IR}}$",  color='brown', linewidth=2, linestyle='-.')
    
    if ECLIPSE_FRACTION > 0:
        ax.axvspan(eclipse_inicio - penumbra_deg, eclipse_inicio, color='gray', alpha=0.1)
        ax.axvspan(eclipse_inicio, eclipse_fin, color='gray', alpha=0.3)
        ax.axvspan(eclipse_fin, eclipse_fin + penumbra_deg, color='gray', alpha=0.1)
        
    ax.set_title(datos["name"], fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])

# Etiquetas globales
for ax in axs[1, :]:
    ax.set_xlabel("Posición orbital [°]", fontsize=11)
for ax in axs[:, 0]:
    ax.set_ylabel("Potencia [W]", fontsize=11)

# Ponemos la leyenda solo en el primer subplot para no saturar
axs_flat[0].legend(loc='upper right', fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.93]) # Ajuste para que el título superior no pise las gráficas
plt.show()


# =============================================================================
# 8. FIGURAS AUXILIARES PARA ANEXOS
# =============================================================================# =============================================================================
# 8. ANÁLISIS AVANZADO A NIVEL DE SISTEMA (TFG - NIVEL MÁSTER)
# =============================================================================

print("\nGenerando gráficas de análisis global de sistemas...")

# -----------------------------------------------------------------------------
# FIGURA AUXILIAR: EVOLUCIÓN TRANSITORIA HACIA RESPUESTA CUASIPERIÓDICA
# -----------------------------------------------------------------------------
# Mostramos cómo evoluciona el satélite desde t=0 hasta la ventana final de análisis.
plt.figure(figsize=(12, 5))

# Seleccionamos nodos representativos del sistema masivo
nodos_transitorio = {
    7: "Bandeja interna",
    1: "Panel nadir",
    5: "Radiador Norte",
    8: "RAFS activo (nodo GTM)"
}
colores_trans = {7: 'black', 1: 'blue', 5: 'cyan', 8: 'orange'}

t_full_horas = sol.t / 3600

for nid, nombre in nodos_transitorio.items():
    plt.plot(t_full_horas, T_global_celsius[model.map[nid]], 
             label=nombre, color=colores_trans[nid], linewidth=1.5)

# Marcamos el inicio de la ventana final de análisis (últimas dos órbitas simuladas)
plt.axvline(x=time_hours[idx_estable], color='red', linestyle='--', linewidth=2, 
            label=f"Inicio ventana final ({time_hours[idx_estable]:.1f} h)")

plt.title(f"Evolución transitoria de nodos globales representativos ({CASE_LABEL})", fontsize=14)
plt.xlabel("Tiempo absoluto [h]", fontsize=12)
plt.ylabel("Temperatura [°C]", fontsize=12)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()


# -----------------------------------------------------------------------------
# FIGURA AUXILIAR: COMPROBACIÓN DEL BALANCE ENERGÉTICO GLOBAL
# -----------------------------------------------------------------------------# -----------------------------------------------------------------------------
# FIGURA AUXILIAR: COMPROBACIÓN DEL BALANCE ENERGÉTICO GLOBAL
# -----------------------------------------------------------------------------
# Reconstruimos la energía total con estricta adherencia a la lógica del solver
Q_in_total = np.zeros(len(t_last_sorted))
Q_out_total = np.zeros(len(t_last_sorted))
Q_gen_total = np.zeros(len(t_last_sorted))
dTdt_num = np.zeros_like(T_last_celsius)

for k, t_val in enumerate(t_last_sorted):
    T_current_K = y_last[:, sort_idx[k]]
    _, in_eclipse_global = model.get_solar_incidence(t_val, 0.0)
    
    q_in_env = 0.0
    q_out_space = 0.0
    q_gen_internal = 0.0
    
    for i, n in enumerate(model.nodes):
        # 1. Cargas internas dinámicas
        q_gen_internal += n.q_eclipse if in_eclipse_global else n.q_nominal
        
        # 2. Cargas externas (Aplica a TODOS los nodos externos, incluyendo Toberas)
        if n.is_ext:
            if "Nadir" in n.name: phase_shift = np.pi 
            elif "Zenit" in n.name: phase_shift = 0.0
            elif "+X" in n.name: phase_shift = np.pi / 2
            elif "-X" in n.name: phase_shift = -np.pi / 2
            else: phase_shift = 0.0
            
            solar_inc_face, _ = model.get_solar_incidence(t_val, phase_shift)
            # Misma lógica ambiental que en el solver para preservar la auditoría energética.
            if "Nadir" in n.name:
                vf_earth = 0.058
            elif "Radiador" in n.name:
                vf_earth = 0.010
            elif "Toberas" in n.name or "+X" in n.name or "-X" in n.name:
                vf_earth = 0.003
            else:
                vf_earth = 0.0

            area_ambiental = (n.area_ext_activa if "Radiador" in n.name
                              else n.area)

            q_ir = area_ambiental * n.epsilon * EARTH_IR * vf_earth
            q_sol = solar_direct_load(n, solar_inc_face)

            solar_inc_global_face, _ = model.get_solar_incidence(t_val, 0.0)
            q_alb = (area_ambiental * n.alpha * S0 * ALBEDO_FACTOR
                     * vf_earth * solar_inc_global_face)
            
            q_in_env += (q_sol + q_alb + q_ir)
            q_out_space += SIGMA * n.epsilon * n.area_ext_activa * (T_current_K[i]**4 - T_SPACE**4)
            
    Q_gen_total[k] = q_gen_internal
    Q_in_total[k] = q_gen_internal + q_in_env
    Q_out_total[k] = q_out_space
    dTdt_num[:, k] = model.compute_derivative(t_val, T_current_K)

# Tasa de variación de la energía interna global [W]
E_dot_alm = np.zeros(len(t_last_sorted))
for i, nodo in enumerate(model.nodes):
    E_dot_alm += nodo.capacitance * dTdt_num[i, :]

# Cuantificación del error residual (Debe ser numéricamente cero)
Residuo_Global = Q_in_total - Q_out_total - E_dot_alm

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)

# Subplot 1: Balance Macro-Energético
ax1.plot(angulo_deg, Q_in_total,
         label=r"Potencia entrante total ($\dot{Q}_{\mathrm{in}}$)",
         color='red', linewidth=2)
ax1.plot(angulo_deg, Q_out_total,
         label=r"Potencia rechazada ($\dot{Q}_{\mathrm{out}}$)",
         color='blue', linewidth=2)
ax1.plot(angulo_deg, E_dot_alm,
         label=r"Variación de energía almacenada ($\dot{E}_{\mathrm{alm}}$)",
         color='black', linestyle='-.', linewidth=1.5)

if ECLIPSE_FRACTION > 0:
    ax1.axvspan(eclipse_inicio - penumbra_deg, eclipse_inicio, color='gray', alpha=0.1)
    ax1.axvspan(eclipse_inicio, eclipse_fin, color='gray', alpha=0.3, label="Umbra")
    ax1.axvspan(eclipse_fin, eclipse_fin + penumbra_deg, color='gray', alpha=0.1)

ax1.set_title(f"Comprobación del balance energético global ({CASE_LABEL})", fontsize=14)
ax1.set_ylabel("Potencia [W]", fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right', fontsize=10)

# Subplot 2: Residuo Numérico
ax2.plot(angulo_deg, Residuo_Global, color='darkred', linewidth=1.2, label=r"Residuo numérico $R(t)$")
ax2.axhline(0, color='black', linestyle='--', linewidth=1)
ax2.set_ylabel("Residuo [W]", fontsize=12)
ax2.set_xlabel("Posición orbital [°]", fontsize=12)
ax2.set_xlim(0, 360)
ax2.set_xticks(np.arange(0, 361, 45))
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='upper right', fontsize=10)

plt.tight_layout()
plt.show()

print(f"Residuo Máximo Absoluto del Integrador Radau: {np.max(np.abs(Residuo_Global)):.4e} W")

# =============================================================================
# 9. COMPROBACIÓN DEL INTEGRADOR CON UN PROBLEMA DE REFERENCIA
# =============================================================================
def comprobacion_integrador_radau():
    print("\n" + "="*50)
    print(" EJECUTANDO COMPROBACIÓN DEL INTEGRADOR RADAU")
    print("="*50)
    
    # Parámetros del problema de referencia
    M_CP = 5000.0  # Inercia térmica [J/K]
    AREA = 1.0     # Área radiante [m^2]
    EPS = 1.0      # Emisividad
    T_INIT = 300.0 # [K]
    T_SIM = 86400.0 # 24 horas [s]
    
    # Modelo de referencia aislado
    nodo_test = Node(1, "Referencia", mass=M_CP/CP_AL, cp=CP_AL, alpha=0.0, epsilon=EPS, 
                     area=AREA, q_nom=0.0, q_ecl=0.0, is_ext=True, T0=T_INIT)
    modelo_test = ThermalModel([nodo_test])
    
    # Sobrescribimos el entorno para aislar la radiación pura al espacio (sin sol, sin albedo, sin IR)
    modelo_test.get_solar_incidence = lambda t, phase: (0.0, True)
    
    # Evaluación con idénticas tolerancias
    t_eval_test = np.linspace(0, T_SIM, 1000)
    sol_test = solve_ivp(modelo_test.compute_derivative, (0, T_SIM), [T_INIT], 
                         method='Radau', t_eval=t_eval_test, rtol=1e-5, atol=1e-7)
    
    T_num = sol_test.y[0]
    
    # Solución analítica
    beta = (3 * EPS * SIGMA * AREA) / M_CP
    T_ana = (T_INIT**-3 + beta * sol_test.t)**(-1/3)
    
    # Cuantificación rigurosa del error
    error_rel = np.abs(T_num - T_ana) / T_ana * 100
    rmse = np.sqrt(np.mean((T_num - T_ana)**2))
    
    print(f"Error Cuadrático Medio (RMSE): {rmse:.4e} K")
    print(f"Error Relativo Máximo: {np.max(error_rel):.4e}%")
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(sol_test.t / 3600, T_ana, 'k-', linewidth=2, label='Solución analítica')
    ax1.plot(sol_test.t / 3600, T_num, 'r--', linewidth=2, label='Solución numérica Radau')
    ax1.set_xlabel('Tiempo [h]', fontsize=12)
    ax1.set_ylabel('Temperatura [K]', fontsize=12)
    ax1.set_title('Comprobación del integrador Radau', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    ax2 = ax1.twinx()
    ax2.plot(sol_test.t / 3600, error_rel, 'b:', linewidth=1.5, label='Error relativo [%]')
    ax2.set_ylabel('Error relativo [%]', color='b', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='b')
    ax2.set_ylim(0, max(1e-4, np.max(error_rel)*1.2)) # Acotado dinámico
    
    plt.tight_layout()
    plt.show()

# Llamada a la ejecución
comprobacion_integrador_radau()







# =============================================================================
# FIGURA PARA CAPÍTULO 8:
# TEMPERATURAS GLOBALES CRÍTICAS EN LA ÚLTIMA ÓRBITA
# =============================================================================

# Escala común para COLD_BOL y HOT_EOL.
# Debe mantenerse idéntica al ejecutar ambos casos para permitir comparación visual.
Y_LIM = (0.0, 21.0)

# Nodos representativos para discusión de arquitectura.
# Se excluyen las toberas AOCS porque su variación térmica externa
# ampliaría la escala vertical y reduciría la legibilidad de los equipos internos.
nodos_plot = [
    {
        "id": 7,
        "label": "Bandeja interna",
        "color": "black",
        "linestyle": "-",
        "linewidth": 2.0,
        "zorder": 3
    },
    {
        "id": 5,
        "label": "Radiador Norte",
        "color": "tab:cyan",
        "linestyle": "-",
        "linewidth": 2.0,
        "zorder": 3
    },
    {
        "id": 8,
        "label": "RAFS activo (nodo GTM)",
        "color": "tab:orange",
        "linestyle": "-",
        "linewidth": 2.4,
        "zorder": 5
    },
    {
        "id": 10,
        "label": "PHM",
        "color": "tab:red",
        "linestyle": "--",
        "linewidth": 2.0,
        "zorder": 4
    },
    {
        "id": 12,
        "label": "SSPA Norte",
        "color": "tab:purple",
        "linestyle": "-.",
        "linewidth": 2.0,
        "zorder": 3
    },
    {
        "id": 19,
        "label": "Batería",
        "color": "tab:green",
        "linestyle": "-",
        "linewidth": 2.0,
        "zorder": 3
    },
    {
        "id": 20,
        "label": "Tanque de propelente",
        "color": "tab:blue",
        "linestyle": ":",
        "linewidth": 2.4,
        "zorder": 5
    }
]

# Comprobación para evitar recortes silenciosos por el límite vertical común.
temperaturas_representadas = np.concatenate([
    T_last_celsius[model.map[nodo["id"]]]
    for nodo in nodos_plot
])

if temperaturas_representadas.min() < Y_LIM[0] or temperaturas_representadas.max() > Y_LIM[1]:
    print(
        "AVISO: alguna temperatura representada queda fuera de Y_LIM. "
        f"Rango real: [{temperaturas_representadas.min():.2f}, "
        f"{temperaturas_representadas.max():.2f}] °C"
    )

fig, ax = plt.subplots(figsize=(8.8, 5.0))

# Fondo de eclipse únicamente en COLD_BOL.
if ECLIPSE_FRACTION > 0:
    ax.axvspan(
        eclipse_inicio - penumbra_deg,
        eclipse_inicio,
        color="0.5",
        alpha=0.10,
        zorder=0
    )

    ax.axvspan(
        eclipse_inicio,
        eclipse_fin,
        color="0.5",
        alpha=0.25,
        zorder=0
    )

    ax.axvspan(
        eclipse_fin,
        eclipse_fin + penumbra_deg,
        color="0.5",
        alpha=0.10,
        zorder=0
    )

    ax.text(
        centro_eclipse_deg,
        Y_LIM[1] - 0.7,
        "Eclipse",
        ha="center",
        va="top",
        fontsize=9
    )

# Curvas de temperatura de nodos globales seleccionados.
for nodo in nodos_plot:
    ax.plot(
        angulo_deg,
        T_last_celsius[model.map[nodo["id"]]],
        label=nodo["label"],
        color=nodo["color"],
        linestyle=nodo["linestyle"],
        linewidth=nodo["linewidth"],
        zorder=nodo["zorder"]
    )

# Formato gráfico orientado a publicación.
ax.set_xlim(0.0, 360.0)
ax.set_ylim(*Y_LIM)

ax.set_xlabel("Posición orbital [°]")
ax.set_ylabel("Temperatura [°C]")

ax.set_xticks(np.arange(0, 361, 45))
ax.set_yticks(np.arange(0, 22, 2))

ax.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.45)
ax.set_axisbelow(True)

# La identificación del caso queda incluida en el archivo y en LaTeX.
# Se evita título interno para no duplicar información con el pie de figura.
fig.subplots_adjust(
    left=0.10,
    right=0.98,
    top=0.97,
    bottom=0.27
)

handles, labels = ax.get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    frameon=False,
    fontsize=9,
    bbox_to_anchor=(0.5, 0.02)
)



plt.show()