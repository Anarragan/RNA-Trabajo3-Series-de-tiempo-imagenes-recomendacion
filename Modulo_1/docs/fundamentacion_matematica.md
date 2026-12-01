# Módulo 1 · Fundamentación matemática

Notación: $r$ = ruta (origen → destino), $d$ = día, $t$ = día de decisión (origen del pronóstico), $h \in \{1,\dots,30\}$ = día del horizonte, $y_{r,d}$ = pasajeros que abordan en origen, $\hat y_{r,t+h}$ = pronóstico hecho en $t$.

---

## 1. Arquitecturas

### 1.1 Entradas (iguales para el MLP y la GRU)

Para la ruta $r$ y el origen $t$:

- **Ventana pasada** $X_{r,t} \in \mathbb{R}^{L\times p}$: para cada uno de los $L$ días $t-L+1,\dots,t$, los pasajeros escalados $z_{r,d} = (y_{r,d}-\mu_r)/\sigma_r$ (media y desviación de la ruta, solo con entrenamiento) más las $p-1$ variables de calendario de ese día. En la red final $L = 14$ y $p = 19$.
- **Calendario futuro** $c_{t} \in \mathbb{R}^{30\cdot 18}$: las variables de calendario de los días $t+1,\dots,t+30$. Se conocen con años de anticipación, así que no filtran información.
- **Ruta** $e_r = E[r] \in \mathbb{R}^{m}$: embedding aprendido ($m = 16$), que permite un **modelo global** para las 216 rutas.

Salida directa (no recursiva): $\hat z_{r,t+1:t+30} \in \mathbb{R}^{30}$, y luego $\hat y = \sigma_r \hat z + \mu_r$.

### 1.2 Perceptrón multicapa (MLP)

$$
a^{(0)} = [\operatorname{vec}(X_{r,t});\ c_t;\ e_r],\qquad
a^{(\ell)} = \operatorname{Dropout}\big(\operatorname{ReLU}(W^{(\ell)}a^{(\ell-1)} + b^{(\ell)})\big),\ \ell = 1..K,
$$
$$
\hat z = W^{(K+1)} a^{(K)} + b^{(K+1)} .
$$

Configuración final: $K=2$ capas de 256 unidades, 287 646 parámetros.

### 1.3 GRU (arquitectura secuencial)

Para cada día $\tau = 1..L$ de la ventana, con entrada $x_\tau$ (fila $\tau$ de $X_{r,t}$) y estado $h_{\tau-1}$:

$$
\begin{aligned}
u_\tau &= \sigma(W_u x_\tau + U_u h_{\tau-1} + b_u) &&\text{(compuerta de actualización)}\\
g_\tau &= \sigma(W_g x_\tau + U_g h_{\tau-1} + b_g) &&\text{(compuerta de reinicio)}\\
\tilde h_\tau &= \tanh\big(W_h x_\tau + g_\tau \odot (U_h h_{\tau-1}) + b_h\big) &&\text{(candidato)}\\
h_\tau &= (1-u_\tau)\odot \tilde h_\tau + u_\tau \odot h_{\tau-1}
\end{aligned}
$$

con $\sigma$ la sigmoide y $\odot$ el producto elemento a elemento (convención de PyTorch). Con dos capas apiladas, la secuencia $h^{(1)}_{1:L}$ es la entrada de la segunda capa. La cabeza une el último estado con el calendario futuro y la ruta:

$$
\hat z = W_2\,\operatorname{Dropout}\Big(\operatorname{ReLU}\big(W_1\,\operatorname{Dropout}([h^{(2)}_L;\ c_t;\ e_r]) + b_1\big)\Big) + b_2 .
$$

Parámetros por capa GRU: $3\,(n_{in}\,n_h + n_h^2 + 2n_h)$. Con $n_{in}=19$, $n_h=128$ en la primera capa y $n_{in}=128$ en la segunda, son 156 288 en total, igual a `gru_arquitectura.csv`. Configuración final: 2 × 128 unidades, 251 294 parámetros.

---

## 2. Función de pérdida

### 2.1 Pérdida para conteos: de la verosimilitud a la L1

La variable objetivo es un conteo $y \in \{0,1,2,\dots\}$. Hay tres modelos probabilísticos candidatos, y cada uno lleva a una pérdida al minimizar $-\log p(y\mid\hat\theta)$:

| Modelo | $-\log p(y\mid\cdot)$ (sin constantes) | Supuesto |
|---|---|---|
| Poisson($\lambda$) | $\lambda - y\log\lambda$ | $\operatorname{Var}(y) = E(y)$ |
| Binomial negativa($\lambda,\alpha$) | $-\log\Gamma(y+\alpha^{-1}) + \log\Gamma(\alpha^{-1}) + (y+\alpha^{-1})\log(1+\alpha\lambda) - y\log(\alpha\lambda)$ | $\operatorname{Var}(y) = \lambda + \alpha\lambda^2$ |
| Laplace($m,b$) | $\lvert y-m\rvert / b$ | colas exponenciales, $m$ = mediana |

**Por qué no Poisson.** En el entrenamiento, la varianza de los pasajeros por ruta y día de la semana es en mediana 36 veces la media (entre 9 y 163 veces en el 80 % central). La sobredispersión es enorme y Poisson subestimaría la incertidumbre.

**Por qué no binomial negativa.** Corrige la sobredispersión, pero con conteos de cientos (352 en promedio) su ventaja de modelar lo discreto pesa poco. Además la cola derecha la dominan los picos de puentes y temporadas, que la binomial negativa penaliza cuadráticamente a través de $\alpha\lambda^2$ y que arrastrarían el ajuste.

**Pérdida elegida: L1 (Laplace).** Si $y\mid x \sim \text{Laplace}(m(x), b)$, entonces

$$
-\log p(y\mid x) = \log(2b) + \frac{|y - m(x)|}{b}
\;\Rightarrow\;
\hat m = \arg\min_m \sum_i |y_i - m(x_i)| ,
$$

y el minimizador de $E|Y - m|$ es la **mediana condicional**. La L1 es robusta a los picos y su pronóstico es la mediana, un valor natural para planear. Se enmascara: solo cuentan los días observados ($\text{faltante}=0$),

$$
\mathcal{L} = \frac{\sum_{i,h} M_{i,h}\,|z_{i,h}-\hat z_{i,h}|}{\sum_{i,h} M_{i,h}} .
$$

### 2.2 Pérdida cuantílica (pinball) desde la Laplace asimétrica

Si $y\mid x \sim \text{ALD}(q_\tau(x), b, \tau)$ (Laplace asimétrica), su densidad es

$$
p(y) = \frac{\tau(1-\tau)}{b}\exp\Big(-\frac{\rho_\tau(y-q_\tau)}{b}\Big),\qquad
\rho_\tau(u) = \max(\tau u,\ (\tau-1)u) = u\,(\tau - \mathbb{1}[u<0]).
$$

Maximizar la verosimilitud equivale a minimizar $\sum_i \rho_\tau(y_i - q_\tau(x_i))$. El minimizador poblacional cumple

$$
\frac{\partial}{\partial q} E[\rho_\tau(Y-q)] = -\tau\,P(Y>q) + (1-\tau)\,P(Y<q) = F(q) - \tau = 0
\;\Rightarrow\; q = F^{-1}(\tau),
$$

es decir, el cuantil $\tau$. Con $\tau=0{,}5$, $\rho_{0.5}(u)=|u|/2$ y se recupera la L1.

**Estimación del P90 en este trabajo.** Las redes se entrenaron con la L1, así que el P90 se obtiene de forma empírica (conformal): $\hat q_{0.9}(r,t+h) = \hat y + m_{r,k}$, con $m_{r,k}$ el cuantil 0,9 de los errores $y-\hat y$ en validación, por ruta y semana del horizonte $k=\lceil h/7\rceil$. Ese cuantil empírico es el minimizador de la pinball sobre los errores de validación.

### 2.3 Recalibración por tipo de día

El margen anterior es un promedio sobre los días de validación (ene–jun 2023) y subestima la cola en temporadas: la cobertura del P90 era 0,78–0,83 en festivos y 0,61–0,79 en fin de año. Sin reentrenar, el margen se multiplica por un factor que depende del tipo de día $c(d) \in \{\text{normal}, \text{festivo/puente}, \text{fin de año}, \text{día bajo}\}$:

$$
\tilde q_\tau(r,d) = \hat y_{r,d} + m_{r,k}(\tau)\,\rho_\tau(c(d)),\qquad
\rho_\tau(c) = \frac{Q_\tau(z\mid c) - Q_{0.5}(z\mid c)}{Q_\tau(z\mid \text{normal}) - Q_{0.5}(z\mid \text{normal})},
$$

donde $z = (y - \hat y^{\text{ing}}_k)/s_r$ son los errores históricos normalizados del ingenuo estacional a $k = 1..5$ semanas (hasta el día anterior a la prueba) y $s_r$ es la escala del MASE. El factor mide cuánto más ancha es la cola superior en ese tipo de día y no depende del nivel de la ruta ni del sesgo de ubicación del ingenuo. En días normales $\rho = 1$.

---

## 3. Métricas

Sea $\mathcal{E}$ el conjunto de pares (ruta, día) observados en la prueba y $e = y - \hat y$.

- $\text{MAE} = \frac{1}{|\mathcal E|}\sum |e|$, $\quad\text{RMSE} = \sqrt{\frac{1}{|\mathcal E|}\sum e^2}$, $\quad\text{WAPE} = \sum|e| / \sum y$.
- **MASE** (Hyndman y Koehler, 2006) con escala estacional $m=7$, calculada solo en el entrenamiento:
$$
\text{MASE} = \frac{1}{|\mathcal E|}\sum_{(r,d)\in\mathcal E}\frac{|e_{r,d}|}{s_r},\qquad
s_r = \frac{1}{|T_r|}\sum_{d\in T_r}|y_{r,d}-y_{r,d-7}| .
$$
MASE < 1 significa que el modelo es mejor, a 30 días, que el ingenuo de 7 días evaluado a un paso dentro del entrenamiento. Es una vara exigente.
- **Cobertura** del cuantil $\tau$: $\ \widehat{C}_\tau = \frac{1}{|\mathcal E|}\sum \mathbb{1}[y \le \hat q_\tau]$. Un cuantil bien calibrado tiene $\widehat C_\tau \approx \tau$.
- **Pérdida cuantílica media**: $\ \text{PL}_\tau = \frac{1}{|\mathcal E|}\sum \rho_\tau(y - \hat q_\tau)$. Premia la calibración y la nitidez a la vez: entre dos cuantiles con la misma cobertura gana el más angosto.
- **Evaluación con origen rodante**: orígenes $t_j$ cada 30 días desde el 30-jun-2023; para cada uno se pronostican $t_j+1..t_j+30$ solo con información hasta $t_j$. El error se reporta por $h$ y por bloques 1–7, 8–14 y 15–30.

---

## 4. Dimensionamiento de flota y conductores

Parámetros por ruta: capacidad $C_r$ (clase dominante), ocupación objetivo $\phi$, distancia $D_r$ (haversine entre cabeceras DIVIPOLA), factor de tortuosidad $\kappa$, velocidad $v$, tiempo en terminal $\delta$, ventana de operación $W_r$ (percentiles 2,5–97,5 % de la hora de despacho).

**Despachos.** Con demanda planeada $\tilde y_{r,d}$ (puntual o cuantil):
$$
N_{r,d} = \left\lceil \frac{\tilde y_{r,d}}{\phi\,C_r} \right\rceil .
$$

**Ciclo y vueltas.**
$$
T_r = \frac{\kappa D_r}{v},\qquad \text{ciclo}_r = 2\,(T_r + \delta),\qquad
V_r = \begin{cases}\left\lfloor W_r/\text{ciclo}_r\right\rfloor & \text{ciclo}_r \le W_r\\[2pt]
1/\lceil \text{ciclo}_r / W_r\rceil & \text{ciclo}_r > W_r\end{cases}
$$

**Vehículos por par.** El sentido de regreso es otra serie. El par $\pi = \{A\to B, B\to A\}$ comparte vehículos y manda el sentido más cargado:
$$
F_{\pi,d} = \left\lceil \frac{\max(N_{A\to B,d},\,N_{B\to A,d})}{V_\pi} \right\rceil,\qquad
F = \sum_\pi \max_{d\in H} F_{\pi,d}.
$$

**Conductores.** Horas de conducción del par en el día $H_{\pi,d} = \max(N)\cdot\text{ciclo}_\pi\cdot(1 + \mathbb 1[T_\pi > 8\text{ h}])$, donde el segundo conductor lo exige la Resolución 315 de 2013, art. 6. Horas por turno $h^{\text{turno}}_d = \min(8,\ J_d/6)$, con $J_d$ la jornada semanal vigente (Ley 2101 de 2021: 47 h desde el 15-jul-2023, 46 h desde el 15-jul-2024):
$$
S_{\pi,d} = \left\lceil \frac{H_{\pi,d}}{h^{\text{turno}}_d}\right\rceil,\qquad
P = \sum_\pi\left\lceil \max_d S_{\pi,d}\cdot\frac{7}{6}\cdot\frac{1}{1-a}\right\rceil,
$$
con $7/6$ por el descanso semanal (CST art. 172) y $a$ el ausentismo.

**Valor del pronóstico (P3).** Con $c_u$ = costo de un pasajero sin atender y $c_o$ = costo de un vehículo-día sobrante, el plan $\tilde y$ cuesta
$$
\text{Costo}(\tilde y) = c_u\sum_{r,d}\big(y_{r,d} - C_r N_{r,d}(\tilde y)\big)^+ + c_o\sum_{r,d}\big(F_{r,d}(\tilde y) - F_{r,d}(y)\big)^+ .
$$
Este es un problema de vendedor de periódicos. Su solución es planear con el cuantil crítico $\tau^* = c_u'/(c_u'+c_o')$, en unidades comparables, y por eso el plan óptimo sube de cuantil a medida que crece el múltiplo de costo del pasajero perdido.
