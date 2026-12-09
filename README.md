# RayTracingGR.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://mabrudsky.github.io/RayTracingGR.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://mabrudsky.github.io/RayTracingGR.jl/dev/)
[![Build Status](https://github.com/mabrudsky/RayTracingGR.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mabrudsky/RayTracingGR.jl/actions/workflows/CI.yml?query=branch%3Amain)

Trazado de rayos (*ray tracing*) en Relatividad General, pensado para correr tanto en **CPU** como en **GPU**.
Integra la ecuación de geodésicas nulas, y del transporte paralelo, sobre un espacio-tiempo curvo. Usa ensembles de
[DiffEqGPU.jl](https://github.com/SciML/DiffEqGPU.jl) para propagar muchos rayos en paralelo.

> **Estado:** en desarrollo (v0.1.0). Hoy se pueden usar la métrica de Kerr en coordenadas de
> Kerr-Schild y de Boyer-Lindquist, su inversa y los símbolos de Christoffel. La propagación de rayos
> está en construcción.

---

# Instalación

```julia
using Pkg
Pkg.add(url = "https://github.com/mabrudsky/RayTracingGR.jl")
```

Requiere Julia 1.10 o posterior. Para correr en GPU hay que instalar además el paquete de la placa:
[CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) (NVIDIA), [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl),
[Metal.jl](https://github.com/JuliaGPU/Metal.jl) (Apple) u [oneAPI.jl](https://github.com/JuliaGPU/oneAPI.jl) (Intel).

---

# Uso rápido

```julia
using RayTracingGR
using StaticArrays

st = Kerr.KerrSchildCoordinates(M = 1.0, a = 0.5)   # también: Kerr.KerrSchildCoordinates(1.0, 0.5)
x  = SVector(0.0, 3.0, 0.05, 1.0)                   # (t, x, y, z)

g    = metric(st, x)          # g_{μν}    :: SMatrix{4,4}
ginv = metric_inverse(st, x)  # g^{μν}    :: SMatrix{4,4}
Γ    = christoffel(st, x)     # Γ^λ_{μν}  :: SArray{Tuple{4,4,4}}, guardado como Γ[μ, ν, λ]

bl = Kerr.BoyerLindquistCoordinates(M = 1.0, a = 0.5)  # también: Kerr.BoyerLindquistCoordinates(1.0, 0.5)
q  = SVector(0.0, 3.0, 1.0, 0.5)                       # (t, r, θ, φ)
g  = metric(bl, q)                                     # mismas funciones para cualquier espacio-tiempo
```

`M` y `a` tienen que ser los dos `Float32` o los dos `Float64`. Además, se exige `M ≥ 0` y `|a| ≤ M`.

Ray tracing (cada columna de `initial_data` es un rayo, `(t, x, y, z, kᵗ, kˣ, kʸ, kᶻ)`):

```julia
using RayTracingGR, StaticArrays
using OrdinaryDiffEqTsit5   # solo para el segundo ejemplo (alg = Tsit5())

# 4 rayos nulos (uno por columna) que salen de x = 10 en dirección -x, con y = 0, 3, 6, 9
initial_data = hcat([0.0, 10.0, 0.0, 0.0, 1.00000000025, -1.0, 0.0, 0.0],
                    [0.0, 10.0, 3.0, 0.0, 1.00015031703, -1.0, 0.0, 0.0],
                    [0.0, 10.0, 6.0, 0.0, 1.00167458108, -1.0, 0.0, 0.0],
                    [0.0, 10.0, 9.0, 0.0, 1.00488376402, -1.0, 0.0, 0.0])

config = Configuration(spacetime = Kerr.KerrSchildCoordinates(M = 1.0, a = 0.1),
                       equations = GeodesicEquationsVacuum(),
                       backend   = CPU(),
                       u0        = SVector{8}(initial_data[:, 1]),
                       tspan     = (0.0, 500.0))
region = PulsarRegion(R_in = 5.0, R_out = 50.0)

# Matriz 8 × rayos con los estados finales (una columna por rayo)
final = propagate(configuration = config,
                  initial_data  = initial_data,
                  region        = region)

# Cambiar el algoritmo o las opciones de solve
final = propagate(configuration = config,
                  initial_data  = initial_data,
                  region        = region,
                  alg           = Tsit5(),
                  reltol        = 1e-10)

# También sin nombres: propagate(config, initial_data, region; alg = Tsit5())
```

- `backend = CPU()` (Float64): `Vern9()` por defecto. GPU (`CUDABackend()`, ..., Float32): `GPUTsit5()` por defecto.
- Tolerancias por defecto: `abstol = reltol = 5 eps(T)`. Más detalle en
  [`dev/PROPAGATE_2026-11-19.md`](dev/PROPAGATE_2026-11-19.md).

## Regiones: dónde se corta cada rayo

La región (`region`) dice dónde se detiene cada rayo. Hay dos:

**`PulsarRegion(R_in, R_out)`**, por ejemplo `PulsarRegion(R_in = 5.0, R_out = 50.0)`:

- `R_in`: radio de la estrella. El rayo se detiene en $r = R_{\text{in}}$.
- `R_out`: radio de escape. El rayo se detiene en $r = R_{\text{out}}$.
- Superficie: `radial_boundary` $= (r - R_{\text{in}})(R_{\text{out}} - r)$, que vale cero en los dos radios.

**`AccretionDiskRegion(R_in, R_out, R_disk_in, R_disk_out)`**, por ejemplo
`AccretionDiskRegion(R_in = 1.85, R_out = 6000.0, R_disk_in = 1.85, R_disk_out = 15.0)`:

- `R_in`: el rayo cae al agujero negro y se detiene en $r = R_{\text{in}}$. Por ahora lo elige el usuario
  (por ejemplo $r_+ + 0.05$, como en Skylight).
- `R_out`: radio de escape. El rayo se detiene en $r = R_{\text{out}}$.
- Los dos radios son una sola superficie, `radial_boundary` $= (r - R_{\text{in}})(R_{\text{out}} - r)$, como en
  el púlsar.
- `R_disk_in`, `R_disk_out`: bordes interior y exterior del disco, sobre el plano $z = 0$
  (`equatorial_plane`). El rayo se detiene si cruza el plano con $R_{\text{disk,in}} \le r \le R_{\text{disk,out}}$
  (`on_disk`); si lo cruza afuera, sigue.

$r$ es el radio de cada sistema de coordenadas (`coordinate_radius`) y $z = r\cos\theta$ la altura sobre el
plano ecuatorial (`coordinate_z`). Para detectar el cruce del plano, `equatorial_plane` usa
`equatorial_coordinate`, que vale cero en el plano y es positiva arriba sin calcular cosenos: $z$ en
Kerr-Schild y $\pi/2 - \theta$ en Boyer-Lindquist. Las dos regiones funcionan en Kerr-Schild y en
Boyer-Lindquist.

**Cómo funciona.** Cada región tiene un archivo en `src/propagate/Callback/Region/` con sus superficies y
sus funciones `condition` y `affect!`, como en DifferentialEquations.jl. La región viaja en los parámetros
`p` del integrador, junto con el espacio-tiempo.

| | CPU (`VectorContinuousCallback`) | GPU (`DiscreteCallback`, todo `@inline` e isbits) |
|---|---|---|
| `condition` | una componente por superficie; DiffEq busca la raíz de la que cambió de signo | al final de cada paso: el rayo cruzó un borde, o $z$ cambió de signo entre $z_{n-1}$ y $z_n$ estando sobre el disco |
| `affect!` | `terminate!` (en el disco, el plano solo sobre el disco) | `move_to_crossing!`: bisección sobre la interpolación del paso y un paso de Newton sobre la superficie cruzada; después `terminate!` |

En GPU no se usa `ContinuousCallback`: con `EnsembleGPUKernel` el integrador se queda sin memoria (DiffEqGPU
issue #219).

Para agregar una región nueva: un archivo en `src/propagate/Callback/Region/` con el `struct` (isbits), sus
superficies y su `boundary_callback` para CPU y para GPU.

## Convenciones

| Elemento | Convención |
|---|---|
| Signatura | $(-,+,+,+)$ |
| Coordenadas de Kerr-Schild | $x^\mu = (t, x, y, z)$ |
| Coordenadas de Boyer-Lindquist | $x^\mu = (t, r, \theta, \phi)$ |
| Christoffel | `Γ[μ, ν, λ]` $= \Gamma^{\lambda}{}_{\mu\nu}$ (índice superior en la **última** posición) |
| Estado de una geodésica | $u = (x^\mu, k^\mu)$: 8 componentes |
| Estado con transporte paralelo | $u = (x^\mu, k^\mu, e_x^\mu, e_y^\mu)$: 16 componentes |

**Métrica de Kerr en coordenadas de Kerr-Schild**

$$
g_{\mu\nu} = \eta_{\mu\nu} + 2H\, l_\mu l_\nu,
\qquad
g^{\mu\nu} = \eta^{\mu\nu} - 2H\, l^\mu l^\nu,
\qquad
\eta_{\mu\nu} = \mathrm{diag}(-1, 1, 1, 1)
$$

con

$$
H = \frac{M r^3}{r^4 + a^2 z^2},
\qquad
l_\mu = \left(1,\ \frac{r x + a y}{r^2 + a^2},\ \frac{r y - a x}{r^2 + a^2},\ \frac{z}{r}\right),
\qquad
l^\mu = \eta^{\mu\nu} l_\nu = \left(-1,\ l_x,\ l_y,\ l_z\right)
$$

donde $r$ es el radio de Kerr, definido implícitamente por

$$
r^2 = \frac{1}{2}\left(\rho^2 - a^2\right) + \sqrt{\frac{1}{4}\left(\rho^2 - a^2\right)^2 + a^2 z^2},
\qquad
\rho^2 = x^2 + y^2 + z^2 .
$$

**Métrica de Kerr en coordenadas de Boyer-Lindquist**

$$
ds^2 = -\left(1 - \frac{2Mr}{\Sigma}\right) dt^2
- \frac{4Mar\sin^2\theta}{\Sigma}\, dt\, d\phi
+ \frac{\Sigma}{\Delta}\, dr^2
+ \Sigma\, d\theta^2
+ \left(r^2 + a^2 + \frac{2Ma^2 r \sin^2\theta}{\Sigma}\right) \sin^2\theta\, d\phi^2
$$

con

$$
\Sigma = r^2 + a^2\cos^2\theta,
\qquad
\Delta = r^2 - 2Mr + a^2 .
$$

Las dos métricas describen el mismo espacio-tiempo. Se pasa de Boyer-Lindquist a Kerr-Schild con
$x + iy = (r + ia)\, e^{i\phi_{KS}} \sin\theta$, $z = r\cos\theta$,
$dt_{KS} = dt + \frac{2Mr}{\Delta}\, dr$ y $d\phi_{KS} = d\phi + \frac{a}{\Delta}\, dr$.
Boyer-Lindquist es singular en los horizontes ($\Delta = 0$) y en el eje ($\sin\theta = 0$);
Kerr-Schild no tiene problemas en los horizontes.

---

# Principios de diseño

Todo el código que corre dentro de un kernel de GPU sigue estas reglas:

- **isbits**: los structs que viajan a la GPU (espacio-tiempo y parámetros) no contienen punteros ni
  arreglos dinámicos.
- **Cero alocaciones**: se usan `SVector`, `SMatrix` y `SArray` de StaticArrays.jl, y las ecuaciones
  son *out-of-place* (devuelven un `SVector` nuevo).
- **Poca memoria y buen uso de caché**: se evitan arreglos intermedios grandes y se busca reducir el
  uso de registros.
- **Derivadas automáticas compatibles con GPU**: los símbolos de Christoffel se obtienen derivando la
  métrica con números duales de ForwardDiff (`Dual`), que también son isbits.
- **Todo genérico a partir de la métrica**: como `christoffel`, cada magnitud física se escribe como
  una función genérica de `(spacetime, x)` que solo usa `metric`, `metric_inverse` y sus derivadas con
  Duales. Una métrica nueva solo define su struct (con `topology`), `metric`, `metric_inverse`,
  `numtype` y `coordinate_radius` (el radio propio de su sistema de coordenadas, usado para los cortes).

---

# Rendimiento

¿Cuánto cuesta, dado un estado $u_n$ de un rayo, obtener el siguiente $u_{n+1}$? Es un paso de integración
completo, igual al que hace la simulación entre dos estados: las evaluaciones del lado derecho $f(u)$ (16
etapas de `Vern9`, más 10 que necesita la interpolación con la que el callback busca el cruce del borde),
la combinación de las etapas, el control del error y el chequeo del borde.

## RayTracingGR con las dos tolerancias

Tolerancias ($\text{reltol} = \text{abstol}$): $5\,\varepsilon_{\text{Float64}} \approx 1.1\times10^{-15}$ (la de
RayTracingGR por defecto) y $10^{-13}$.

![Costo de un paso de integración en CPU](benchmark/integration_step.png)

| CPU, Float64 | $5\,\varepsilon \approx 1.1\times10^{-15}$ | $10^{-13}$ |
|---|---|---|
| Geodésica: un paso $u_n \to u_{n+1}$ | $\approx 4.6\ \mu\text{s}$ | $\approx 4.8\ \mu\text{s}$ |
| Geodésica: trayectoria completa (emisión → borde) | $\approx 72$ pasos $\to \approx 0.33\ \text{ms}$ | $\approx 35$ pasos $\to \approx 0.17\ \text{ms}$ |
| Transporte paralelo: un paso $u_n \to u_{n+1}$ | $\approx 4.7\ \mu\text{s}$ | $\approx 4.9\ \mu\text{s}$ |
| Transporte paralelo: trayectoria completa (emisión → borde) | $\approx 68$ pasos $\to \approx 0.32\ \text{ms}$ | $\approx 33$ pasos $\to \approx 0.16\ \text{ms}$ |
| Error: variación de las cantidades conservadas (mediana / p99)¹ | $2.8\times10^{-14}$ / $2.8\times10^{-13}$ | $3.6\times10^{-12}$ / $2.0\times10^{-11}$ |

¹ Transporte paralelo de $10^4$ rayos en Kerr (Boyer-Lindquist, $a = 0.6$) con disco de acreción, el
escenario de la comparación con Skylight (sección siguiente).

El costo de un paso no depende de la tolerancia; con $10^{-13}$ la trayectoria necesita la mitad de pasos y
el error es $\sim 100$ veces mayor.
El transporte paralelo cuesta casi lo mismo que la geodésica: $\Gamma^\lambda{}_{\mu\nu}k^\mu$ se calcula una
vez y se usa para las tres ecuaciones ($k$, $e_x$, $e_y$).

Cómo se mide (`benchmark/integration_step.jl`, BenchmarkTools):

1. Para cada tolerancia, se integra un rayo del púlsar en Kerr-Schild ($a = 0.9$, $5 < r < 50$) y se
   guarda cada estado $u_n$ con el tamaño de paso $h_n$ que usó la simulación.
2. Para 7 estados a lo largo del rayo, desde la emisión hasta el borde, `@benchmark` repite muchas veces
   el mismo paso $u_n \to u_{n+1}$. Rearmar el integrador antes de cada repetición no se cuenta.
3. Panel izquierdo: la barra es la mediana; los puntos son los 7 estados. El costo no depende de dónde
   está el rayo ni del tamaño del paso.
4. Panel derecho: la trayectoria completa es la cantidad de pasos del rayo por la mediana del paso.

Notas:

- Entre corridas el resultado varía poco (en cuatro corridas: geodésica $4.6$ a $4.8\ \mu\text{s}$,
  transporte paralelo $4.7$ a $4.9\ \mu\text{s}$), lo mismo que entre las dos tolerancias.
- Una trayectoria tarda (pasos) $\times$ (costo de un paso), más un costo fijo por cada llamada a
  `propagate` (armar el problema y devolver el resultado), que se reparte entre todos los rayos de la
  llamada. Es chico frente a una trayectoria: medido como `propagate` de un rayo menos `solve` del mismo
  rayo ($\approx 330\ \mu\text{s}$), da entre $1$ y $30\ \mu\text{s}$ según la corrida.

Para volver a medir y regenerar el gráfico:

```bash
julia --project=benchmark benchmark/integration_step.jl
```

## Comparación con Skylight (misma tolerancia)

Las dos librerías con la **misma tolerancia** ($\text{reltol} = \text{abstol} = 10^{-13}$), el mismo integrador
(`Vern9`), las mismas versiones de OrdinaryDiffEq y SciMLBase, los mismos datos iniciales y guardando lo
mismo (solo el estado final de cada rayo). Transporte paralelo de $10^4$ rayos en Kerr (Boyer-Lindquist,
$a = 0.6$) con disco de acreción, CPU, Float64 (2026-12-06, commit `a017d88`).

![Comparación con Skylight a la misma tolerancia](benchmark/skylight_comparison.png)

| CPU, Float64, tolerancia $10^{-13}$ | Skylight | RayTracingGR | RayTracingGR / Skylight |
|---|---|---|---|
| Simulación completa, 8 hilos | $2.38\ \text{s}$ | $2.14\ \text{s}$ | $0.89$ |
| Simulación completa, 1 hilo | $9.13\ \text{s}$ | $8.58\ \text{s}$ | $0.96$ |
| Un paso $u_n \to u_{n+1}$ | $4.7\ \mu\text{s}$ | $4.2\ \mu\text{s}$ | $0.89$ |
| Una evaluación de $f(u)$ | $88\ \text{ns}$ | $76\ \text{ns}$ | $0.86$ |
| Una evaluación de Christoffel | $35\ \text{ns}$ (fórmulas analíticas) | $64\ \text{ns}$ (derivación automática) | $1.85$ |
| Memoria pedida (8 hilos) | $0.96\ \text{GiB}$ | $0.77\ \text{GiB}$ | |
| Error (mediana / p99) | $3.6\times10^{-12}$ / $2.0\times10^{-11}$ | $3.6\times10^{-12}$ / $2.0\times10^{-11}$ | |

- Con la misma tolerancia las dos dan el mismo error y el mismo resultado físico (1862 rayos en el disco,
  102 en el horizonte, 8036 escapan), y RayTracingGR es $1.12$ veces más rápida con 8 hilos y $1.04$ veces
  con 1 hilo. Los cocientes son la mediana ronda por ronda de corridas intercaladas.
- Christoffel cuesta más en RayTracingGR, pero $f(u)$ cuesta menos: $\Gamma^\lambda{}_{\mu\nu}k^\mu$ se
  calcula una vez y se reusa para las tres ecuaciones.
- Skylight, tal como lo llama `integrate`, guarda además todos los pasos de cada rayo: $3.16\ \text{s}$ y
  $6.55\ \text{GiB}$ con 8 hilos.
- El paso cuesta distinto que en la sección anterior porque la métrica (Boyer-Lindquist en lugar de
  Kerr-Schild) y la región son otras.

---

# Estructura del proyecto

## Carpetas y archivos

<details>
<summary><b>RayTracingGR.jl/</b></summary>

```text
RayTracingGR.jl/
├── Project.toml                      # dependencias y compatibilidad
├── README.md                         # para usuarios
└── CONTRIBUTING.md                   # guía para colaboradores
```

<blockquote>

<details>
<summary><b>src/</b>: código de la librería</summary>

```text
src/
├── RayTracingGR.jl               # módulo principal: imports, includes y exports
└── RayTracing_types.jl           # tipos abstractos raíz de toda la librería
```

<blockquote>

<details>
<summary><b>configuration/</b>: configuración y parámetros del integrador</summary>

```text
configuration/
├── configuration.jl          # punto de entrada (includes)
└── config_types.jl           # IntegrationParameters, Configuration
```

</details>

<details>
<summary><b>spacetime/</b>: métricas y Christoffel</summary>

```text
spacetime/
├── spacetime.jl              # punto de entrada; declara metric / metric_inverse / numtype / coordinate_radius
├── spacetime_types.jl        # AbstractKerrSpacetime, AbstractCoordinate
├── coordinates.jl            # CartesianCoordinate, SphericalCoordinate (exportados)
├── christoffel.jl            # christoffel genérico (fallback) vía ForwardDiff
└── Kerr/
    ├── Kerr.jl               # submódulo `Kerr`
    ├── KerrSchildCoordinates.jl  # struct + metric, metric_inverse, numtype, coordinate_radius, coordinate_z, equatorial_coordinate
    └── BoyerLindquistCoordinates.jl  # struct + metric, metric_inverse, numtype, coordinate_radius, coordinate_z, equatorial_coordinate
```

</details>

<details>
<summary><b>propagate/</b>: ecuaciones, callbacks y propagate</summary>

```text
propagate/
├── propagate.jl              # punto de entrada (includes)
├── propagate_types.jl        # subtipos abstractos de propagación (AbstractRegion)
├── equations.jl              # RHS: geodésica y transporte paralelo
├── ensemble.jl               # tipos de ecuaciones, rhs + Ensemble_Problem
├── Callback/
│   ├── callback.jl           # punto de entrada: declara boundary_callback + includes
│   ├── move_to_crossing.jl   # GPU: bisección + paso de Newton (común a las regiones)
│   └── Region/
│       ├── PulsarRegion.jl   # struct + superficies + callbacks CPU y GPU
│       └── AccretionDiskRegion.jl  # struct + superficies + on_disk + callbacks CPU y GPU
└── Solve/
    ├── solve.jl              # punto de entrada: propagate, tolerancia 5 eps(T), opciones por defecto
    ├── solve_cpu.jl          # CPU: Vern9() por defecto, EnsembleThreads()
    └── solve_gpu.jl          # GPU: GPUTsit5() por defecto, EnsembleGPUKernel(backend)
```

</details>

</blockquote>

</details>

<details>
<summary><b>test/</b>: tests</summary>

```text
test/
└── runtests.jl
```

<blockquote>

<details>
<summary><b>metric/</b>: métricas y Christoffel</summary>

```text
metric/
├── christoffel_tests_KerrSchildCoordinates.jl  # ∇g = 0 (Float64 y Float32)
├── kerr_schild_tests.jl      # constructores, isbits, cero alocaciones
├── christoffel_tests_BoyerLindquistCoordinates.jl  # ∇g = 0 (Float64 y Float32)
└── boyer_lindquist_tests.jl  # constructores, isbits, alocaciones, g·g⁻¹ = I, det g,
                              # igual a Kerr-Schild transformada, límite a = 0
```

</details>

<details>
<summary><b>propagate/</b>: ecuaciones, callbacks y propagate</summary>

```text
propagate/
├── ensemble_tests.jl         # chequeos de Ensemble_Problem, ecuaciones sin alocar
├── callback_tests.jl         # corte del púlsar en CPU y en el kernel de GPU
├── disk_region_tests.jl      # disco: pega, cruza el plano afuera, cae, escapa (CPU y kernel de GPU)
├── solve_tests.jl            # propagate: valores por defecto, Float64 (Vern9), Float32, errores
└── constants_of_motion_tests.jl  # 𝒩, E, L_z y Carter Q se conservan a lo largo de los rayos
```

</details>

<details>
<summary><b>gpu/</b>: tests en GPU real (Pkg.test los corre solo si hay GPU)</summary>

```text
gpu/
├── gpu_tests.jl              # busca la GPU (NVIDIA, AMD, Intel o Apple) e incluye los tests; sin GPU los saltea
├── backend_cuda.jl           # lo que depende de cada GPU: backend, nombre,
├── backend_amdgpu.jl         #   código LLVM del kernel (chequeo de memoria)
├── backend_oneapi.jl
├── backend_metal.jl
├── propagate_gpu_tests.jl    # propagate en GPU: memoria, corte en ulp, CPU Float64, disco
└── callback_gpu_tests.jl     # boundary_callback con solve en GPU: memoria, corte en ulp, CPU
```

</details>

</blockquote>

</details>

<details>
<summary><b>benchmark/</b>: mediciones de rendimiento</summary>

```text
benchmark/
├── Project.toml                  # entorno propio (BenchmarkTools)
├── benchmarks.jl                 # tiempos con @btime (se corre a mano)
├── integration_step.jl           # costo de un paso u_n → u_{n+1} en CPU (@benchmark) + gráfico
└── integration_step.png          # gráfico de la sección "Rendimiento"
```

</details>

<details>
<summary><b>docs/</b> y <b>dev/</b>: documentación y notas de desarrollo</summary>

```text
docs/                             # Documenter.jl
dev/
├── TAREAS.md                     # lista de tareas (fuente de verdad)
├── REVISION_2026-11-12.md        # revisión de código con soluciones propuestas
└── PROPAGATE_2026-11-19.md       # mediciones: tolerancias, algoritmos y corte en el borde
```

</details>

</blockquote>

</details>

## Cómo se cargan los archivos

Todo pertenece al módulo `RayTracingGR`, salvo el submódulo `Kerr`. Los archivos se incluyen en este
orden:

```mermaid
flowchart TD
    A[RayTracingGR.jl] --> B[RayTracing_types.jl]
    A --> C[configuration/configuration.jl]
    C --> C1[config_types.jl]
    A --> D[spacetime/spacetime.jl]
    D --> D1[spacetime_types.jl]
    D --> D4[coordinates.jl]
    D --> D2[christoffel.jl]
    D --> D3["function metric end<br/>function metric_inverse end"]
    D --> K["Kerr/Kerr.jl<br/>(module Kerr)"]
    K --> K1[KerrSchildCoordinates.jl]
    K --> K2[BoyerLindquistCoordinates.jl]
    A --> E[propagate/propagate.jl]
    E --> E1[propagate_types.jl]
    E --> E2[equations.jl]
    E --> E3[Callback/callback.jl]
    E3 --> E31["function boundary_callback end"]
    E3 --> E32[move_to_crossing.jl]
    E3 --> E33[Region/PulsarRegion.jl<br/>Region/AccretionDiskRegion.jl]
    E --> E4[ensemble.jl]
    E --> E5[Solve/solve.jl]
    E5 --> E51["function default_algorithm end<br/>function solve_ensemble end"]
    E5 --> E52[solve_cpu.jl]
    E5 --> E53[solve_gpu.jl]
```

`metric`, `metric_inverse` y `christoffel` se declaran **una sola vez** en el módulo principal. Cada
submódulo de espacio-tiempo, como `Kerr`, importa `metric` y `metric_inverse` y les **agrega un método**
para su propio tipo. `christoffel` tiene un método genérico (fallback) que sirve para cualquier
espacio-tiempo: deriva `metric` con números duales. Así, todos los espacio-tiempos comparten las mismas
funciones y el despacho múltiple elige la implementación correcta.

Los callbacks siguen el mismo patrón: `Callback/callback.jl` declara `boundary_callback`, y cada región
(`Region/PulsarRegion.jl`, `Region/AccretionDiskRegion.jl`) le agrega un método para CPU
(`VectorContinuousCallback`) y otro para GPU (`DiscreteCallback` + `move_to_crossing!`, que deja el rayo
sobre la superficie cruzada).

`Solve/solve.jl` sigue el mismo patrón: declara `default_algorithm` y `solve_ensemble`, y cada backend
agrega su versión: `solve_cpu.jl` (`Vern9()`, `EnsembleThreads()`) y `solve_gpu.jl` (`GPUTsit5()`,
`EnsembleGPUKernel(backend)`). `propagate` elige todo a partir de `configuration.backend`.

## Flujo de cálculo de un rayo

```mermaid
flowchart LR
    CFG["Configuration<br/>(spacetime, equations,<br/>backend, u0, tspan)"] --> EP[Ensemble_Problem]
    ID["initial_data<br/>(matriz N × rayos)"] --> EP
    EP --> P["IntegrationParameters<br/>(spacetime, region)<br/>→ p, isbits"]
    EP --> RHS["geodesic_equations_Vacuum<br/>parallel_transport_equations_Vacuum"]
    P --> RHS
    RHS --> CH["christoffel(spacetime, x)"]
    CH --> M["metric(spacetime, x::Dual)<br/>→ ∂g"]
    CH --> MI["metric_inverse(spacetime, x)<br/>→ g⁻¹"]
    EP --> ENS["EnsembleProblem"]
    PR["propagate(configuration,<br/>initial_data, region)"] --> EP
    PR --> P
    PR --> CB["boundary_callback(region, backend)"]
    ENS --> SOL["solve_ensemble<br/>CPU: Vern9 + EnsembleThreads<br/>GPU: GPUTsit5 + EnsembleGPUKernel"]
    CB --> SOL
    SOL --> OUT["estados finales<br/>(matriz N × rayos)"]
```

## Jerarquía de tipos

```text
AbstractRayTracing
├── AbstractSpacetime
│   └── AbstractKerrSpacetime
│       ├── KerrSchildCoordinates{T}          (M, a, topology = CartesianCoordinate)
│       └── BoyerLindquistCoordinates{T}      (M, a, topology = SphericalCoordinate)
├── AbstractCoordinate                        → valores del campo `topology`
│   ├── CartesianCoordinate
│   └── SphericalCoordinate
├── AbstractConfiguration
│   ├── IntegrationParameters{S, R}           (spacetime, region) → viaja a la GPU como `p`
│   └── Configuration{N, T, S, E, B}          → se queda en la CPU
└── AbstractPropagate
    ├── AbstractEquationSet                   → el tipo de ecuación define la física (vacío, ...)
    │   ├── GeodesicEquationsVacuum
    │   └── ParallelTransportEquationsVacuum
    └── AbstractRegion                        → región donde se integra cada rayo (cortes)
        ├── PulsarRegion{T}                   (R_in, R_out)
        └── AccretionDiskRegion{T}            (R_in, R_out, R_disk_in, R_disk_out)

ChristoffelTag                                (tag de ForwardDiff, fuera de la jerarquía)
```

---

# Contribuir

Cómo agregar un espacio-tiempo nuevo y cómo correr los tests está en
[`CONTRIBUTING.md`](CONTRIBUTING.md).

---

<!-- Oculto por ahora (pendiente: revisar CITATION.bib antes de mostrarlo).
# Cómo citar

Si usás RayTracingGR.jl en un trabajo, podés citarla con [`CITATION.bib`](CITATION.bib).

---
-->

# Licencia

MIT. Ver [`LICENSE`](LICENSE).
