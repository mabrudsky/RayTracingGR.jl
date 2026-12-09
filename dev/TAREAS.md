# Tareas pendientes — RayTracingGR.jl

Registro de trabajo para continuar entre sesiones.
Detalle y código propuesto de cada punto: [REVISION_2026-11-12.md](REVISION_2026-11-12.md) (el número `#N` remite a esa revisión).

Reglas de trabajo:
- No ejecutar nada sin autorización explícita; por defecto solo revisión y sugerencias.
- Respetar la estructura actual; solo corregir inconsistencias y bugs.
- GPU: todo isbits, sin alocaciones, SArray, mínima RAM, máximo uso de caché.

Estado: `[ ]` pendiente · `[~]` en curso · `[x]` hecho

---

## Revisión 2026-11-12 (orden sugerido)

<details>
<summary><b>Bloque 1: Bugs ✅ completo (2026-11-12 / 2026-11-13)</b></summary>

**#1 — `KerrSchildCoordinates(1.0, 0.5)` siempre daba error** (commit `fcd4edc`)

Causa: antes había solo dos formas de crear el objeto.

| Llamada | Qué hacía |
|---|---|
| `KerrSchildCoordinates(M=1.0, a=0.5)` (con nombres) | ✅ creaba el objeto |
| `KerrSchildCoordinates(M, a)` (sin nombres, con cualquier número) | ❌ mostraba un error |

La segunda estaba pensada para rechazar valores de tipo inválido (por ejemplo `Int`), pero como era la
única forma sin nombres, también rechazaba `KerrSchildCoordinates(1.0, 0.5)`, que es válida.

| Llamada | Antes | Ahora |
|---|---|---|
| `KerrSchildCoordinates(M=1.0, a=0.5)` | ✅ | ✅ |
| `KerrSchildCoordinates(1.0, 0.5)` | ❌ error (bug) | ✅ |
| `KerrSchildCoordinates(1, 0.5)` | ❌ error | ❌ error (correcto) |

| Archivo | Cambio |
|---|---|
| `src/spacetime/Kerr/KerrSchildCoordinates.jl` | Sin `@with_kw`: constructor interno `{T}(M, a)` con validación por `throw`; métodos posicional `(M::T, a::T)`, keywords `(; M, a)` y fallback `(::Real, ::Real)` con error claro. Se conserva `topology`. |

Uso: `KerrSchildCoordinates(M=1.0, a=0.5)` y `KerrSchildCoordinates(1.0, 0.5)`.

**#2 — `Configuration` no se podía construir** (commit `cf75af8`)

| Archivo | Cambio |
|---|---|
| `src/RayTracing_types.jl` | Se eliminó `AbstractPhysicalModel`. |
| `src/configuration/config_types.jl` | Se eliminó el campo `model` de `Configuration` e `IntegrationParameters`. |
| `src/propagate/ensemble.jl` | `p = IntegrationParameters(spacetime)`; firmas sin el parámetro `M`. |

Decisión: la física la define el tipo de ecuación (`GeodesicEquationsVacuum`). Si una ecuación futura tiene parámetros (p. ej. plasma `ωp`), van dentro de su struct.

**#3 — Un sistema de coordenadas era un subtipo de espacio-tiempo** (commit `cf75af8`)

| Archivo | Cambio |
|---|---|
| `src/spacetime/spacetime_types.jl` | `AbstractCoordinate <: AbstractRayTracing` (antes `<: AbstractSpacetime`). |

Decisión: se conserva el campo `topology` (futuros sistemas de coordenadas de Kerr y callbacks).

**#4 — El largo de `u0` no estaba ligado a la ecuación** (commit `edd944e`)

| Archivo | Cambio |
|---|---|
| `src/propagate/equations.jl` | Firmas `SVector{8,T}` (geodésica) y `SVector{16,T}` (transporte paralelo). |
| `src/propagate/ensemble.jl` | `state_length(eq)` (8 / 16) + chequeo en `Ensemble_Problem`. |

**#5 — Mezcla silenciosa de Float32 / Float64** (commit `9abbe00`)

| Archivo | Cambio |
|---|---|
| `src/spacetime/spacetime.jl` | Declaración `function numtype end`. |
| `src/spacetime/Kerr/Kerr.jl` | `numtype` agregado al `import`. |
| `src/spacetime/Kerr/KerrSchildCoordinates.jl` | `numtype(::KerrSchildCoordinates{T}) where {T} = T`. |
| `src/propagate/ensemble.jl` | Chequeo `numtype(spacetime) === T` en `Ensemble_Problem`. |

**Qué detecta ahora `Ensemble_Problem` antes de integrar**

| Error de configuración | Mensaje |
|---|---|
| Largo de `u0` distinto al de la ecuación | `DimensionMismatch: ParallelTransportEquationsVacuum needs u0 of length 16, got 8` |
| Precisión distinta entre el espacio-tiempo y `u0` | `ArgumentError: spacetime uses Float64 but u0 uses Float32; use the same precision ...` |
| Filas de `initial_data` ≠ largo de `u0` | `DimensionMismatch` (ya existía) |

**Verificación final del bloque** (test existente 3/3 + chequeo manual no agregado al repo)

| Caso | Resultado |
|---|---|
| `KerrSchildCoordinates(1.0, 0.5)` / `(1, 0.5)` | ✅ `KerrSchildCoordinates{Float64}` / `ArgumentError` claro |
| `Configuration` + `Ensemble_Problem` (Float64 y Float32) | ✅ `EnsembleProblem` |
| Coordenada como `spacetime` | ❌ `MethodError` al construir `Configuration` |
| Transporte paralelo con `u0` de 8 | ❌ `DimensionMismatch` claro |
| Espacio-tiempo Float64 + `u0` Float32 (y viceversa) | ❌ `ArgumentError` claro |
| Lado derecho Float32 | ✅ resultado Float32, 0 alocaciones (148 ns) |

</details>

<details>
<summary><b>Bloque 2: Dependencias ✅ completo (2026-11-13)</b></summary>

**#12. `DifferentialEquations` → `SciMLBase`** (commit `024b515`)

La librería solo usa `ODEProblem`, `EnsembleProblem` y `remake`, que están en `SciMLBase`.
`DifferentialEquations` instalaba además todos los solvers de CPU (`OrdinaryDiffEq` y otros), que no se
usan: los solvers de GPU vienen en `DiffEqGPU`.

| Archivo | Cambio |
|---|---|
| `Project.toml` | `SciMLBase` (compat `3.50`) en lugar de `DifferentialEquations`. |
| `src/RayTracingGR.jl` | `import DifferentialEquations as DE` → `import SciMLBase`. |
| `src/propagate/ensemble.jl` | `DE.ODEProblem`, `DE.remake`, `DE.EnsembleProblem` → `SciMLBase.…` |

**#13. `BenchmarkTools` solo en tests** (commits `024b515` y `d702886`)

| Archivo | Cambio |
|---|---|
| `Project.toml` | `BenchmarkTools` pasa de `[deps]` a `[extras]`; `[targets] test = ["Test", "BenchmarkTools"]`. |

Los tests ahora se corren con `Pkg.test()`:

| Comando | Antes | Ahora |
|---|---|---|
| `julia --project=. -e 'using Pkg; Pkg.test()'` | ✅ | ✅ |
| `julia --project=. test/runtests.jl` | ✅ | ❌ no encuentra `BenchmarkTools` |

**#14. Quitar `Parameters` y `import KernelAbstractions as KA`** (commit `024b515`)

| Archivo | Cambio |
|---|---|
| `Project.toml` | Se quitó `Parameters`. |
| `src/RayTracingGR.jl` | Sin `import Parameters: @with_kw`; `using KernelAbstractions` → `import KernelAbstractions as KA`. |
| `src/spacetime/Kerr/Kerr.jl` | Se borró `using Parameters` (sin uso desde el #1). |
| `src/configuration/config_types.jl` | `@with_kw` → `Base.@kwdef`; `B <: KA.Backend`. |
| `src/propagate/ensemble.jl` | `B <: KA.Backend` en las tres firmas. |

`using KernelAbstractions` traía todos los nombres del paquete (`CPU`, `@kernel`, `synchronize`, ...)
dentro de la librería, aunque solo se usa el tipo `Backend`. Con `import ... as KA` no se trae ningún
nombre suelto y se escribe `KA.Backend`, que es el mismo tipo. El backend se sigue eligiendo igual
desde el script del usuario:

```julia
using RayTracingGR
using KernelAbstractions   # CPU()   — o: using CUDA → CUDABackend()

cfg = RayTracingGR.Configuration(spacetime = st, equations = RayTracingGR.GeodesicEquationsVacuum(),
                                 backend = CPU(), u0 = u0, tspan = (0.0, 1.0))
```

Único cambio visible: si falta un campo al construir `Configuration`, el error ahora es
`UndefKeywordError: keyword argument 'u0' not assigned`.

</details>

<details>
<summary><b>Bloque 3: Estructura ✅ completo (2026-11-13)</b></summary>

- [x] #9 Unificar los dos `_Ensemble_Problem` con una función `rhs(...)` (2026-11-13)

  | Archivo | Cambio |
  |---|---|
  | `src/propagate/ensemble.jl` | `rhs(::GeodesicEquationsVacuum)` / `rhs(::ParallelTransportEquationsVacuum)`; un solo `Ensemble_Problem` con `ODEProblem{false}(rhs(equations), ...)`. Se borraron los dos `_Ensemble_Problem`. |

  Decisión del usuario: los tipos concretos de ecuaciones se quedan en `ensemble.jl`; `propagate_types.jl`
  es solo para subtipos abstractos de propagación (hoy vacío: `AbstractEquationSet` tiene que seguir en
  `RayTracing_types.jl` porque `Configuration` lo usa y se carga antes). Ecuación nueva = `struct` +
  `state_length` + `rhs` en `ensemble.jl`.
- [x] #10 Renombrar el submódulo `kerr` → `Kerr` y limpiar imports y exports redundantes (2026-11-13)

  | Archivo | Cambio |
  |---|---|
  | `src/spacetime/Kerr/Kerr.jl` | `module kerr` → `module Kerr`; se quitaron 6 imports sin uso (`AbstractSpacetime`, `AbstractCoordinate`, `SphericalCoordinate`, `AbstractChristoffel`, `ChristoffelTag`, `_Γcomp`) y `export metric, metric_inverse, christoffel`. |
  | `src/spacetime/spacetime.jl` | Se borró `using .kerr`. |
  | `src/RayTracingGR.jl` | `export kerr` → `export Kerr`. |
  | `test/…/christoffel_tests_KerrSchildCoordinates.jl`, `README.md`, `CONTRIBUTING.md` | `kerr.` → `Kerr.`; paso 3 de "Agregar un nuevo espacio-tiempo" corregido. |

  Decisión del usuario: `KerrSchildCoordinates` **no** se exporta (a propósito). Se usa siempre con el
  nombre de la familia adelante: `Kerr.KerrSchildCoordinates(M = 1.0, a = 0.9)`. Los submódulos de
  espacio-tiempo van en CamelCase y no exportan nada.
- [x] #11 Fallback genérico de `christoffel`; eliminar `AbstractChristoffel` (2026-11-13)

  | Archivo | Cambio |
  |---|---|
  | `src/spacetime/christoffel.jl` | `christoffel(spacetime::AbstractSpacetime, position::SVector{4,T})` = `_christoffel_ForwardDiff(...)` (sirve para cualquier espacio-tiempo); `struct ChristoffelTag end` sin `AbstractChristoffel`. |
  | `src/spacetime/Kerr/KerrSchildCoordinates.jl` | Se borró el método `christoffel` de Kerr (lo cubre el genérico). |
  | `src/spacetime/Kerr/Kerr.jl` | Ya no importa `christoffel` ni `_christoffel_ForwardDiff`. |
  | `README.md`, `CONTRIBUTING.md` | Jerarquía de tipos, árbol de carpetas y pasos para agregar un espacio-tiempo (ya no hace falta escribir `christoffel`). |

  Decisión del usuario: el fallback `metric_inverse = inv(metric)` **queda pendiente** hasta que haya
  métricas numéricas sin expresión analítica (ver tarea agregada abajo).

</details>

<details>
<summary><b>Bloque 4: GPU ✅ completo (2026-11-13)</b></summary>

- [-] #6 ~~Contracción directa de Γ sin armar el SArray completo~~ — **DESCARTADO por legibilidad** (2026-11-13)

  Se probó (prototipo fuera del repo) calcular Γ^λ_{μν}k^μk^ν dentro de la ecuación sin armar Γ:
  mismo resultado (dif. 3e-17 en Float64), 0 alocaciones y más rápido en CPU (geodésica 88.5 → 63.2 ns
  en Float64, 96.3 → 53.0 ns en Float32; transporte 143 → 130 ns). Decisión del usuario: la versión
  actual (`christoffel` + producto punto a punto) es mucho más legible para quien no conoce Julia, y se
  mantiene. `christoffel.jl` es solo para Christoffel. Retomar solo si la velocidad en GPU lo exige.
- [x] #7 `ntuple(f, 4)` → `ntuple(f, Val(4))` (2026-11-13)

  | Archivo | Cambio |
  |---|---|
  | `src/spacetime/christoffel.jl` | En `_christoffel_ForwardDiff` (versión activa), los dos `ntuple` usan `Val(4)`, con el comentario `# Val(4): fixed size known at compile time (unrolled loops, required for GPU kernels)`. El bloque comentado de abajo no se tocó. |

  Sin cambio medible en CPU (`christoffel` 65 ns, 0 alocaciones, tipo inferido `SArray{Tuple{4,4,4},T}` en
  Float64 y Float32): la ganancia es la garantía de tamaño fijo al compilar en kernels de GPU.
- [x] #8 Parte 2: `initial_data` tiene que estar en la CPU (2026-11-13)

  | Archivo | Cambio |
  |---|---|
  | `src/propagate/ensemble.jl` | Chequeo en `Ensemble_Problem`: `KA.get_backend(initial_data) isa KA.CPU`, si no `ArgumentError` claro. |

  Motivo: DiffEqGPU 3.20.1 corre `prob_func` en la CPU (`solve.jl`, línea 199) y lee una columna de
  `initial_data` por rayo; un arreglo de GPU daría lectura escalar (lentísima o error). Se usa
  `get_backend` en lugar de `isa Array` para aceptar arreglos de CPU como `view` o `transpose`.
  La parte 1 (`save_everystep = false`, `save_start = false`) pasó a la tarea del backend/`solve`
  (más abajo), porque la librería todavía no llama a `solve`.

</details>

<details>
<summary><b>Bloque 5: Tests y orden</b></summary>

- [x] #15 Benchmarks a `benchmark/`; tests de isbits, cero alocaciones y Float32 (2026-11-13)

  | Archivo | Cambio |
  |---|---|
  | `test/metric/christoffel_tests_KerrSchildCoordinates.jl` | Sin `@btime` (se mantienen los `println` de \|∇g\|); nuevo testset Float32 (atol `1e-5`, máx. medido ~1e-7). |
  | `test/metric/kerr_schild_tests.jl` (nuevo) | Constructores y errores (`Int`, precisión mixta, `M < 0`, `\|a\| > M`); isbits y 0 alocaciones de `metric`, `metric_inverse`, `christoffel` (Float64/Float32). |
  | `test/propagate/ensemble_tests.jl` (nuevo) | Casos válidos e inválidos de `Ensemble_Problem` (los 5 chequeos + coordenada como spacetime); isbits de `IntegrationParameters`; 0 alocaciones en las dos ecuaciones. GPU simulado con un arreglo cuyo `get_backend` no es CPU. |
  | `test/runtests.jl` | Incluye los tres archivos. |
  | `benchmark/benchmarks.jl`, `benchmark/Project.toml` (nuevos) | Los `@btime` de antes, con su entorno (`[sources]` apunta a `..`). |
  | `Project.toml` | `BenchmarkTools` fuera de `[extras]`, `[targets]` y `[compat]`. |
  | `.gitignore` | `/benchmark/Manifest*.toml`. |
  | `README.md`, `CONTRIBUTING.md` | Árbol de carpetas; tabla de tests y sección "Benchmarks". |

  Tests: 3 → 54.
- [x] #16 Varios (2026-11-16: hechas las partes 2, 3 y 4; 2026-11-17: parte 1 reordenada, commit `65730b6`)
  - [x] Parte 1: callback de terminación. Funciona en CPU y en GPU (A30, 10⁶ rayos); carpeta `Callback/`
    reordenada el 2026-11-17 (región y backends CPU/GPU en archivos separados; ver la tarea más abajo).
    Consideraciones del usuario (2026-11-16): (1) cómo detectar el borde depende del sistema de coordenadas;
    (2) depende del escenario (púlsar, disco, binaria): primero el púlsar de Skylight-Pulsar; (3) en CPU,
    `ContinuousCallback` + `terminate!`; en GPU, si no anda, buscar otra estrategia isbits que reproduzca el
    resultado, guardando solo el estado final; congelar el lado derecho (como Skylight-Pulsar) es la
    **última opción**; (4) estructura intuitiva y modular, y el código no depende del sentido de
    integración (lo deciden las etapas previa y posterior; en GPU $\lambda$ tiene que crecer, así que se
    invierte $k^\mu$).
    - [x] `coordinate_radius(spacetime, point)`: un método en cada archivo de métrica (Kerr-Schild: radio de
      Kerr $r$; Boyer-Lindquist: `point[2]`). Declarado en `spacetime.jl` y exportado.
    - [x] Experimento (fuera del repo): púlsar en Kerr-Schild ($a = 0.1$, $5 < r < 50$, 400 rayos).
      CPU `Tsit5` y kernel `GPUTsit5` en `EnsembleGPUKernel(CPU())`, cada uno con `ContinuousCallback` +
      `terminate!` y con `DiscreteCallback` + interpolación a mano (bisección sobre `integrator(t)` +
      `change_t_via_interpolation!`): los cuatro cortan los 400 rayos en el borde correcto (38 en $R_\text{in}$,
      362 en $R_\text{out}$), a 2e-14 del borde en Float64 y 3e-5 en Float32; CPU contra kernel 4e-10
      (Float64) / 3e-5 (Float32). Igual con DiffEqGPU 3.20.1 y 3.21.6. Sin alocación extra por callback.
    - [x] Primera implementación (2026-11-16), `ContinuousCallback` + `terminate!` para CPU y GPU
      (después, la versión de GPU se reemplazó por `DiscreteCallback` + bisección; ver abajo):

      | Archivo | Cambio |
      |---|---|
      | `src/propagate/propagate_types.jl` | `abstract type AbstractRegion <: AbstractPropagate end` |
      | `src/propagate/Callback/callback.jl` | `PulsarRegion{T}(R_in, R_out)` (isbits, constructores como las métricas); `region_condition` = $(r - R_\text{in})(R_\text{out} - r)$ con `coordinate_radius`; `boundary_callback(region)` → `ContinuousCallback(condition, terminate!)` (luego elegido según el backend, ver abajo), lee el espacio-tiempo de `integrator.p`. Reemplaza el código viejo comentado. |
      | `src/RayTracingGR.jl` | Exporta `PulsarRegion`, `boundary_callback`. |
      | `test/propagate/callback_tests.jl` | Constructores, isbits (también de la condición del callback), condición en KS y BL, y 40 rayos integrados con `Tsit5` y con `GPUTsit5` en `EnsembleGPUKernel(CPU())`, Float64 y Float32. |

      Uso: `cb = boundary_callback(region, configuration)`; GPU: `solve(ep, GPUTsit5(), EnsembleGPUKernel(backend); callback = cb, merge_callbacks = true, save_everystep = false, ...)`; CPU: `Tsit5()` y `EnsembleThreads()` (sin `merge_callbacks`).
    - [x] Primera prueba en la A30 (2026-11-16, DiffEqGPU 3.21.6, CUDA.jl 6): **fallan las dos**,
      `ContinuousCallback` y la alternativa `DiscreteCallback` + bisección del script, con
      "Out of dynamic GPU memory (trying to allocate 664 bytes)".
      Causa (verificada): el integrador de la GPU es un `struct` mutable; si se pasa a una función que no se
      inlinea, escapa al heap de la GPU (664 B por hilo). DiffEqGPU lo arregló con `@inline` en el PR #207
      (dic. 2022) "when not using Continuous callbacks"; para `ContinuousCallback` sigue abierto el #219
      (el PR #221 que lo intentaba se cerró sin integrar; los tests oficiales usan 2 trayectorias). En el
      script, `affect!` e `inside` no eran `@inline`.
      Medición con el kernel en CPU (bytes alocados por rayo; 636 B es la base de todas las variantes):
      Continuous 1452, Continuous con condición `@inline` 1372, Discrete + bisección sin `@inline` 1308,
      **Discrete + bisección todo `@inline` 636** (sin escape). `DiscreteCallback` + `terminate!` solo
      (como en 2023) no escapa en GPU pero corta un paso después del borde (9/2000 en el borde).
    - [x] `boundary_callback` elige el callback según el backend (decisión del usuario: automático):
      `boundary_callback(region, configuration)` o `boundary_callback(region, backend)`;
      `KA.CPU` → `ContinuousCallback` + `terminate!`; `KA.GPU` → `DiscreteCallback` + bisección (50 pasos)
      sobre `integrator(t)` + `change_t_via_interpolation!` + `terminate!`, todo `@inline`.
      Tests: tipo de callback según backend, isbits de condición y `affect!`, rayos en el borde con el
      kernel sobre la CPU (Float64/Float32).
    - [x] Confirmado en la A30 (2026-11-16, DiffEqGPU 3.21.6, CUDA.jl 6.4.2, Float32, tol 1e-6) con
      `test/gpu/callback_gpu.jl` (`boundary_callback(region, CUDABackend())`):

      | Prueba | Resultado |
      |---|---|
      | ¿El código de GPU pide memoria mientras corre? | No (`no allocations inside the kernel`) |
      | 10 000 rayos | 871 en la estrella, 9129 escapan, 0 sin cortar, error máx. 3.8e-5, 0.009 s |
      | 100 000 rayos | 8893 / 91 107 / 0, error máx. 4.6e-5, 0.065 s |
      | 1 000 000 rayos | 89 154 / 910 846 / 0, error máx. 4.6e-5, 0.809 s |
      | Comparación con la CPU (10 000 rayos) | mismos 871 / 9129; los 10 000 en el mismo borde; dif. relativa máx. 1.0e-4 |

      Nota: la sesión de Jupyter del cluster ve solo 0.73 GiB de la A30 (probablemente una porción MIG);
      alcanzó para 10⁶ rayos. Advertencias de CUDA por `LD_LIBRARY_PATH` con `/usr/local/cuda`: no afectan.
  - [x] Parte 2: se borró `src/Document/Chat_Copilot/analisis_raytracing.md` (notas de Copilot desactualizadas; quedan en el historial de git).
  - [x] Parte 3: se borró `src/configuration/utils_config_path.jl` (todo comentado, de otro proyecto) y su `include` en `configuration.jl`.
  - [x] Parte 4: en `_christoffel_ForwardDiff` el argumento `k` pasó a llamarse `spacetime` (`k` es el momento del fotón en el resto del código). El bloque comentado de abajo no se tocó.

</details>

<details>
<summary><b>Bloque 6: Tests de validación (diferenciación automática de Christoffel y métricas)</b></summary>

Objetivo: el test de $\nabla g = 0$ se hizo para verificar que la diferenciación automática de
Christoffel funcione y que las métricas estén bien escritas. Pero $\nabla g = 0$ es una identidad
algebraica: solo prueba $g\,g^{-1} = I$ y las convenciones de índices. Estos tests cubren lo que falta.
Detalle en `REVISION_2026-11-12.md` §17–21. Agregados el 2026-11-12, sin fecha límite.

- [ ] #17 **Diferenciación automática vs diferencias finitas** (objetivo: AD). Comparar `christoffel`
  con el $\Gamma$ armado a partir de derivadas por diferencias finitas centradas,
  $\partial_\sigma g_{\mu\nu} \approx \dfrac{g_{\mu\nu}(x + h\,e_\sigma) - g_{\mu\nu}(x - h\,e_\sigma)}{2h}$,
  con $h \sim 10^{-6}$ (por la escala) y tolerancia relativa $\sim 10^{-7}$ en Float64. Es la prueba
  independiente de ForwardDiff.
- [ ] #18 **Vector nulo de Kerr-Schild** (objetivo: métrica). Comprobar
  $\eta^{\mu\nu} l_\mu l_\nu = 0$, $g^{\mu\nu} l_\mu l_\nu = 0$ y $g_{\mu\nu} l^\mu l^\nu = 0$, con
  $l^\mu = \eta^{\mu\nu} l_\nu$. Valida `_H_l`.
- [ ] #19 **Límite $a = 0$** (objetivo: métrica). Comparar `metric` con Schwarzschild en Kerr-Schild
  escrito a mano: $2H = \dfrac{2M}{r}$, $l_\mu = \left(1, \dfrac{x}{r}, \dfrac{y}{r}, \dfrac{z}{r}\right)$.
- [ ] #20 **Ricci $= 0$ (vacío)** (objetivo: métrica + AD). Comprobar

  $$
  R_{\mu\nu} = \partial_\lambda \Gamma^\lambda{}_{\mu\nu} - \partial_\nu \Gamma^\lambda{}_{\mu\lambda}
  + \Gamma^\lambda{}_{\lambda\sigma} \Gamma^\sigma{}_{\mu\nu} - \Gamma^\lambda{}_{\nu\sigma} \Gamma^\sigma{}_{\mu\lambda} \approx 0
  $$

  derivando `christoffel` con Duales anidados (prueba también la AD de segundo orden) o con
  diferencias finitas. Es la prueba más fuerte de que la métrica es solución de las ecuaciones de Einstein.
- [x] #21 (hecho 2026-11-19) **Constantes de movimiento** a lo largo de una geodésica integrada (cadena completa:
  métrica → $\Gamma$ → ecuaciones → solver). Comprobar $g_{\mu\nu} k^\mu k^\nu = 0$, $E = -k_t$,
  $L_z = x\,k_y - y\,k_x$ (índices bajos) y la constante de Carter. Depende de tener la propagación
  (`Ensemble_Problem` + `solve`) funcionando.

  Hecho en `test/propagate/constants_of_motion_tests.jl` (decisión del usuario: todo en el test, la librería no
  cambia; $Q$ es específica de Kerr). En Kerr-Schild, $p_\theta = \cot\theta\,(x\,k_x + y\,k_y) - r\sin\theta\,k_z$
  (de $x + iy = (r + ia)\sin\theta\,e^{i\varphi}$) y
  $Q = p_\theta^2 + \cos^2\theta\,(L_z^2/\sin^2\theta - a^2E^2)$. Cambio entre el principio y el final de cada rayo
  (100 rayos del púlsar, $a = 0.1$ y $0.9$), medido: Float64 con `Vern9`: $\mathcal{N} \sim 5\times10^{-15}$,
  $E \sim 2\times10^{-15}$, $L_z \sim 10^{-14}$, $Q \sim 10^{-13}$; Float32 con `Tsit5`: $\mathcal{N} \sim 2\times10^{-6}$,
  $E \sim 10^{-6}$, $L_z \sim 3\times10^{-6}$, $Q \sim 10^{-4}$. Tolerancias del test ~10 veces más. Tests: 182/182.

**Notas**
- Para todos: evaluar varios puntos, incluyendo dentro del horizonte ($r < r_+$), cerca del eje y en
  Float32 (con tolerancias más laxas).
- #21: la constante de Carter **no** es genérica (sale del tensor de Killing de Kerr), así que va como
  método específico de `AbstractKerrSpacetime`.

</details>

---

## Tareas agregadas por el usuario

<!-- Formato: - [ ] (YYYY-MM-DD, para: YYYY-MM-DD o "sin fecha") descripción -->

- [x] (2026-11-16, para: 2026-11-17; hecho 2026-11-17) **Reordenar toda la carpeta `src/propagate/Callback/`**. Hecho:
  `callback.jl` (índice: `function region_condition end`, `function boundary_callback end`, includes, método con
  `Configuration`), `Region/PulsarRegion.jl`, `boundary_callback_cpu.jl`, `boundary_callback_gpu.jl`.
  `AbstractRegion` queda en `propagate_types.jl`; regiones sin `module`; tests sin cambios. Texto original:
  Los callbacks
  funcionan (CPU con `ContinuousCallback`, GPU con `DiscreteCallback` + bisección; probado en la A30 con
  10⁶ rayos), pero según el usuario la implementación **no es modular y no respeta la estructura de la
  librería**. Hoy todo está en un solo archivo, `callback.jl`: la región `PulsarRegion` (struct y
  constructores), `region_condition` y las dos versiones de `boundary_callback` (CPU y GPU). Solo
  `AbstractRegion` está en `propagate_types.jl`. Antes de mover nada: proponer la estructura nueva
  siguiendo el patrón del resto de la librería (por ejemplo, cómo está organizado `spacetime/`) y
  esperar el OK del usuario. Mantener los tests (`test/propagate/callback_tests.jl`) y el script de GPU
  (`test/gpu/callback_gpu.jl`) funcionando.

### Funciones físicas genéricas — A PEDIDO (2026-11-13)
**Principio:** cada magnitud (frecuencias, energía, lapse/shift, tétradas, curvatura, callbacks...) se
implementa siguiendo el **patrón de `christoffel`**: función genérica de `(spacetime, x)` que solo usa
`metric`, `metric_inverse` y derivadas por Duales; sirve para cualquier métrica.
**No se planifica por adelantado:** el usuario pide cada función cuando la necesita.
Descartado: jerarquía de simetrías, Killing a mano, descubrimiento de Killing, `lapse2`.
Pendiente: cálculo del horizonte de eventos. Mientras tanto, el radio interior $R_{\text{in}}$ del disco
lo elige el usuario (por ejemplo $r_+ + 0.05$, como en Skylight).

---

- [x] (2026-11-13, para: sin fecha; hecho 2026-11-19, commit `d4d50c6`) **Usar `configuration.backend` para elegir el integrador** (CPU / GPU). Hecho con `propagate` en `src/propagate/Solve/` (mismo patrón que `Callback/`). Detalle y mediciones en [PROPAGATE_2026-11-19.md](PROPAGATE_2026-11-19.md).

  | Archivo | Cambio |
  |---|---|
  | `src/propagate/Solve/solve.jl` (nuevo) | `propagate(configuration, initial_data, region; alg, kwargs...)` → matriz `N × n` (column-major). Declara `default_algorithm` y `solve_ensemble`. Tolerancia `default_tolerance(T) = 5 eps(T)`. Opciones por defecto (se pueden cambiar): `abstol`, `reltol`, `adaptive = true`, `save_everystep = false`, `save_start = false`. Fijas: `trajectories`, `callback` (y en GPU `batch_size`, `merge_callbacks`): cambiarlas da `ArgumentError`. |
  | `src/propagate/Solve/solve_cpu.jl` (nuevo) | `Vern9()` por defecto, `EnsembleThreads()`. Algoritmo de GPU con `CPU()` → `ArgumentError`. |
  | `src/propagate/Solve/solve_gpu.jl` (nuevo) | `GPUTsit5()` por defecto, `EnsembleGPUKernel(backend)`, `batch_size = 50_000` (como Skylight-Pulsar), `merge_callbacks = true`. |
  | `src/propagate/Callback/boundary_callback_gpu.jl` | Paso de Newton después de la bisección: `Δλ = -c / (∂_μ c k^μ)` (dual de ForwardDiff), `u ← u + Δλ f(u)`. Corte en Float32: de ~9 ulp a 1–3 ulp. |
  | `src/RayTracingGR.jl` | Imports `Vern9`, `GPUTsit5`, `EnsembleGPUKernel`, `GPUODEAlgorithm`, `derivative`; `export propagate`. |
  | `test/propagate/solve_tests.jl` (nuevo) | Valores por defecto; CPU Float64 con `Vern9`; Float32 con `Tsit5` (versión CPU de `GPUTsit5`); errores. |
  | `test/propagate/callback_tests.jl` | El kernel de GPU deja el rayo a ≤ 3 ulp del borde. |

  Decisiones del usuario (2026-11-19): el algoritmo se pasa como el de SciML/DiffEqGPU (`alg = Tsit5()`), sin tipos propios; CPU usa Float64 y Float32 es solo para GPU, pero no se prohíbe Float32 en CPU (los tests se separan por caso); `batch_size` solo en GPU y fijo; el registro de la corrida (método, tolerancias) queda en la aplicación. Tests: 166/166.
- [x] (2026-11-19, para: sin fecha; hecho 2026-11-19) **Confirmar en la A30 el paso de Newton del callback de GPU** con `test/gpu/propagate_gpu.jl`. Resultado en la A30 (DiffEqGPU 3.21.6, CUDA.jl 6.4.2, Julia 1.12.6, Float32): sin memoria pedida dentro del kernel; 10⁴ / 10⁵ / 10⁶ rayos con 0 sin cortar, 1 ulp (p99) y 3 ulp (máx.) del borde, 0.91 s con 10⁶; contra CPU Float64 (10⁴ rayos): todos en el mismo borde, dif. relativa mediana 3.1e-7 y p99 8.7e-6. Texto original: que no haya alocaciones dentro del kernel (escape del integrador) y que el corte quede a 1–3 ulp. Probado solo con el kernel sobre la CPU. Script listo: `test/gpu/propagate_gpu.jl` (memoria en el kernel, corridas de 10⁴ a 10⁶ rayos con `propagate`, corte en ulp con y sin Newton, comparación con CPU Float64). En la notebook sin GPU: todo OK (2 y 3 ulp como máximo con 2000 y 20 000 rayos; sin Newton, 10 ulp). Correr en el cluster (el script activa su entorno `test/gpu/`): `julia -t auto test/gpu/propagate_gpu.jl` desde la raíz, o `julia -t auto propagate_gpu.jl` desde `test/gpu/`.

  Texto original de la tarea:

  | Backend | Integradores | Ensemble | Paquete |
  |---|---|---|---|
  | `CPU()` | `Tsit5`, `Vern7`, `Vern9` | `EnsembleThreads()` | `OrdinaryDiffEqTsit5`, `OrdinaryDiffEqVerner` (agregados 2026-11-13) |
  | GPU (`CUDABackend()`, ...) | `GPUTsit5`, `GPUVern7`, `GPUVern9` | `EnsembleGPUKernel(backend)` | `DiffEqGPU` |

  Idea GPU: `solve(ep, GPUTsit5(), EnsembleGPUKernel(configuration.backend); trajectories = n, save_everystep = false, save_start = false, dt = ...)`.
  Parte 1 del #8: sin `save_everystep = false` DiffEqGPU reserva `pasos × rayos` en la GPU (`lowerlevel_solve.jl`, líneas 83-85; p. ej. 10⁶ rayos × 1000 pasos × 8 Float32 = 32 GB, contra 32 MB solo con el estado final); `output_func` filtra recién después de integrar. Falta decidir cómo se elige el método y `dt`.

  Medición de referencia (2026-11-13, Intel Core Ultra 7 155H, 22 hilos, Kerr a = 0.9, `dt = 0.01` fijo, 2000 rayos × 1000 pasos), ns por paso y por rayo:

  | | `Tsit5` 1 hilo | `Tsit5` + `EnsembleThreads()` | `GPUTsit5` + `EnsembleGPUKernel(CPU())` |
  |---|---|---|---|
  | Geodésica Float64 | 666 | 122 | 510 |
  | Geodésica Float32 | 620 | 108 | 620 |
  | Transporte Float64 | 1007 | 214 | 858 |
  | Transporte Float32 | 824 | 153 | 801 |

- [ ] (2026-11-13, para: sin fecha) **Sección "Cómo citar" del README**: está oculta en un comentario HTML (`<!-- ... -->`). `CITATION.bib` ya corregido (versión `v0.1.0`, email `@gmail.com`); falta decidir cuándo mostrarla (descomentar).

- [ ] (2026-11-13, para: sin fecha) **Fallback genérico de `metric_inverse`** (`inv(metric(st, x))` para `AbstractSpacetime`), cuando se implementen métricas numéricas sin expresión analítica de la inversa. Postergado del #11. Ojo: si una métrica analítica se olvida su inversa, el fallback la cubre en silencio (más lento, menos preciso en Float32).

- [x] (2026-11-19, para: sin fecha; hecho 2026-12-06, commits `e5f7926` y `9fce99b`) Revisada y rehecha: callbacks por región (CPU `VectorContinuousCallback`, GPU `DiscreteCallback` que solo mira el plano sobre el disco), `AccretionDiskRegion(R_in, R_out, R_disk_in, R_disk_out)`; sigue igual que Skylight en los $10^4$ rayos. Texto original: **Revisar la implementación de la región de disco** (`AccretionDiskRegion`), agregada el 2026-11-19 para la comparación con Skylight (`Ray-Tracing-Spin-GRG/Comparacion_Skylight_RayTracingGR/`). Pedido del usuario: revisarla con calma después. Puntos a mirar: la condición $c = (r - R_{\min})(R_{\max} - r)\,z$ y la regla `stops_at_boundary` (qué superficie se cruzó); el cambio del callback de GPU de "$c \le 0$" a "cambio de signo entre `uprev` y `u`" (afecta también al púlsar; reconfirmar en la A30); `coordinate_z`; si se quiere el mismo comportamiento que el callback de Skylight (`black_hole_accretion_disk.jl`). Ya validado contra Skylight en CPU: los $10^4$ rayos de la comparación terminan en el mismo lugar (disco, horizonte, escape) y el estado final coincide hasta $10^{-14}$.

- [ ] (2026-11-19, para: sin fecha) **Profiling de RayTracingGR** (pedido del usuario; sin `perf`, que no anda en WSL). Herramientas: `Profile` de Julia + ProfileView.jl o PProf.jl (flame graph de un paso), `Profile.Allocs` (de dónde salen los $0.62\ \text{GiB}$ de `propagate` con $10^4$ rayos y los $\sim 4.8\ \text{kB}$ por paso), `@code_warntype` en las funciones calientes, BenchmarkTools para confirmar cada mejora; en GPU, `CUDA.@profile` (Nsight). Hacerlo con el entorno común de la comparación (mismas versiones que Skylight). Avance 2026-12-06: con los callbacks nuevos la simulación pide $0.77\ \text{GiB}$; los $0.15\ \text{GiB}$ extra salen de DiffEqBase (`invokelatest` en `find_first_continuous_callback`, ~80 B por paso con `VectorContinuousCallback`), y el usuario decidió dejarlo. Script de la medición: `Profile.Allocs` por sitio de DiffEq.

- [-] (2026-11-19; DESCARTADO 2026-12-06 por el usuario: Christoffel siempre por diferenciación automática, no se agrega ni se propone el analítico) ~~**Opcional: Christoffel analítico para Kerr**~~ como método específico (la derivación automática queda como respaldo genérico). Es la única desventaja medida contra Skylight: Christoffel $69$ contra $38\ \text{ns}$ ($1.8$ veces), $\approx 10\%$ de un paso. Va contra el principio de calcular todo desde la métrica: decisión del usuario. Actualización 2026-12-06 (commit `a017d88`): con la contracción nueva RayTracingGR ya es más rápido que Skylight (transporte paralelo, 1.12 veces con 8 hilos), y Christoffel ($64$ contra $35\ \text{ns}$, $1.85$ veces) es lo único en lo que sigue siendo más caro: $\approx 0.8\ \mu\text{s}$ de un paso de $4.2\ \mu\text{s}$, porque con el callback se evalúa 26 veces por paso.

- [x] (2026-11-19, para: 2026-11-20; hecho 2026-12-09: `Pkg.test("RayTracingGR")` en la A30 con commit `78455c3`, 247/247, CUDA.jl 6.3.1, Julia 1.13) **Correr los tests de GPU en la A30** (el usuario lo corre). Desde 2026-12-09 es solo `using Pkg; Pkg.test("RayTracingGR")` con la librería instalada (sin entornos ni scripts aparte): `test/gpu/gpu_tests.jl` encuentra la GPU y corre `propagate_gpu_tests.jl` y `callback_gpu_tests.jl`. Ojo: en la A30 se vieron solo 1.5 GiB libres y `LD_LIBRARY_PATH` con CUDA 12 del sistema (warnings de `libcusparse.so.12`). Mirar sobre todo el chequeo de memoria: en Intel `move_to_crossing!` pide memoria (tarea de abajo). Texto anterior: correr `test/gpu/propagate_gpu.jl`, parte [4] (disco en GPU real) y reconfirmar el púlsar con el callback de GPU nuevo (cambio de signo entre `uprev` y `u`). Ahora el script elige la GPU con `GPU=...` (por defecto `cuda` fuera de macOS). Más urgente desde 2026-12-06: los callbacks de GPU se rehicieron (`condition_*_gpu` / `affect_*_gpu!` + `move_to_crossing!`, commit `e5f7926`) y solo se probaron con el kernel ejecutado en la CPU; correr también `test/gpu/callback_gpu.jl`. Desde `a017d88` también cambiaron las ecuaciones (`dot` de LinearAlgebra sobre `SVector`, revisado en el LLVM en Float32: sin llamadas al runtime ni memoria), `radial_boundary` y `equatorial_coordinate`; todo sin compilar todavía en una GPU real.

- [ ] (2026-11-19, para: sin fecha) **Probar todo el proyecto en una MacBook Pro M2 con GPU (Metal)**. Ya hecho el 2026-11-19: `propagate` da un error claro si se usa Float64 en una GPU que no lo soporta (`KernelAbstractions.supports_float64`), y `test/gpu/propagate_gpu.jl` funciona con CUDA, AMD, Intel o Apple (`GPU=cuda|amdgpu|oneapi|metal`, un entorno y un `backend_*.jl` por GPU). Falta, en la Mac:
  1. Instalar RayTracingGR en la Mac (desde GitHub, o `Pkg.develop` con la ruta nueva: las rutas `D:/...` de los entornos son de Windows) y correr `Pkg.test()`.
  2. (Desde 2026-12-09 lo hace el mismo `Pkg.test()`: en macOS carga Metal.jl y corre `test/gpu/`.) Antes: correr `julia -t auto test/gpu/propagate_gpu.jl` (Metal por defecto en macOS). Lo más importante: que el callback de GPU (bisección + paso de Newton con ForwardDiff) compile en Metal **sin pedir memoria dentro del kernel**, y que todo ande en Float32.
  3. Ajustar `test/gpu/backend_metal.jl` si algo falla: está escrito sin probar (nombre del dispositivo, memoria, `Metal.@device_code_llvm`).
  4. Si se quiere repetir la comparación con Skylight en la Mac: copiar a mano `D:\Famaf\My_Package\Skylight.jl` (la versión modificada, sin git) y `Ray-Tracing-Spin-GRG/Comparacion_Skylight_RayTracingGR/`, y rehacer `entorno_comun/` con las rutas de la Mac (sección 8.1 de su README). Skylight no tiene GPU: en la Mac se compara en CPU.

- [x] (2026-12-09, para: sin fecha; hecho 2026-12-09: `move_to_crossing!` mueve el estado a mano, `integrator.u = integrator(t)`, `integrator.t = t`; todos los tests OK en la Intel Arc) **Intel (oneAPI): el kernel pide memoria y no compila**. Visto con `Pkg.test()` en la Intel Arc de la notebook (oneAPI.jl 2.9.0, Julia 1.13.4): `InvalidIRError: call to gpu_malloc` en los 8 tests de GPU. Origen: `move_to_crossing!` (`src/propagate/Callback/move_to_crossing.jl:24`) llama a `change_t_via_interpolation!` de DiffEqGPU, que hace `Int(round((integrator.t - t) / integrator.dt))`; si la conversión falla arma un `InexactError`, y eso pide memoria. CUDA.jl reemplaza esas excepciones por código sin memoria (en la A30 no aparecía); oneAPI.jl no. Posible arreglo: mover el estado sin `change_t_via_interpolation!` (`integrator.u = integrator(t_out)`, `integrator.t = t_out`; después se termina el rayo). Esperando decisión del usuario (cambia `src/`).

- [ ] (2026-12-09, para: sin fecha) **GPU: rayos rasantes (límite conocido)**. La condición de GPU (`DiscreteCallback`) solo mira el final de cada paso: un rayo que entra a r < R_in (o sale a r > R_out) y vuelve dentro de un mismo paso no se corta. Visto en la Intel Arc: 1 de 1000 rayos (r mínimo 4.988 con R_in = 5) escapa en la GPU y choca la estrella en CPU. En una imagen: el contorno de la estrella (o del horizonte en el disco) levemente irregular. Se probó detectarlo (cambio de signo de dr/dλ con duales en cada paso + bisección del mínimo de r): corrige, pero cuesta +17–20 % en el púlsar y +35–46 % en el disco en la GPU (mediciones intercaladas, 2·10⁴ rayos); con 24 iteraciones en vez de 50 no mejora. Descartado por el usuario por el costo. Idea a medir si se retoma: calcular dr/dλ solo cuando el rayo está cerca de R_in o R_out. El test `callback_gpu_tests.jl` tolera ≤ m/500 rayos.

- [ ] (2026-12-09, para: sin fecha) **Cuando DiffEqGPU admita KernelAbstractions 0.10**: ampliar nuestro compat (`KernelAbstractions = "0.9, 0.10"`), sacar `continue-on-error` del job `pre` en `.github/workflows/CI.yml` y volver a correr los tests en GPU. Motivo (visto con el resolvedor y en el CI): DiffEqGPU 3.21.7 (la última, 2026-12-09) pide KernelAbstractions 0.9.38–0.9.48; las versiones de Metal (≤ 1.11.1), oneAPI (≤ 2.9.3) y AMDGPU (≤ 2.8.0) que aceptan KA 0.9 exigen LLVM.jl ≤ 9.13.2, y eso (a) baja CUDA.jl a 6.3.1 en el entorno de los tests y (b) rompe el CI en Julia 1.14 beta (`pre`): LLVM.jl 9 no tiene LLVMExtra para Julia 1.14 / LLVM 23, GPUCompiler no precompila y `Pkg.test` aborta. Con Julia 1.10, 1.12 y 1.13 todo OK.

- [ ] (2026-11-19, para: sin fecha) **Probar en GPUs de AMD e Intel** (pedido del usuario: no olvidar las otras GPUs). (2026-12-09: Intel probado en la Intel Arc con `Pkg.test()`; ver la tarea de arriba.) `test/gpu/backend_amdgpu.jl` (AMDGPU.jl, `ROCBackend`) y `test/gpu/backend_oneapi.jl` (oneAPI.jl, `oneAPIBackend`) están escritos sin probar: correr `GPU=amdgpu` / `GPU=oneapi julia -t auto test/gpu/propagate_gpu.jl` cuando haya una de esas GPUs y ajustar lo que falle. Algunas GPUs de Intel no tienen Float64: el chequeo de `propagate` ya lo cubre. `test/gpu/callback_gpu.jl` sigue siendo solo para CUDA (generalizarlo igual si hace falta).

- [x] (2026-12-06, para: sin fecha; hecho 2026-12-06, mediciones repetidas con Chrome cerrado: Skylight 2.31 s, RayTracingGR 2.17 s, 1.07 veces más rápido) **Actualizar el README de `Comparacion_Skylight_RayTracingGR/`** (proyecto local) con las mediciones del 2026-12-06 (callbacks nuevos: RayTracingGR 1.12 veces más rápido que Skylight, $0.77\ \text{GiB}$; N2 $5.6$ contra $4.8\ \mu\text{s}$) y con los nombres nuevos de `AccretionDiskRegion`. Los CSV de `datos/` ya tienen las corridas nuevas. Corregido después el mismo día: esa comparación era contra Skylight guardando todos los pasos; el informe final (corridas intercaladas, guardando lo mismo, commit `a017d88`) da RayTracingGR 1.12 veces más rápido con 8 hilos y 1.04 con 1 hilo.

- [ ] (2026-12-06, para: sin fecha) **Comparar con Skylight también la geodésica sola** (8 componentes). La comparación de `Comparacion_Skylight_RayTracingGR/` es de transporte paralelo (16 componentes) y sus resultados no valen para la geodésica: cambia el peso de Christoffel, de la contracción y del callback. Aclarado en un recuadro al principio de su README.

### Propuestas en evaluación (no confirmadas)
- `Configuration`: `tspan::Tuple{T,T}` no convierte tipos; `(0.0, 100)` da un `MethodError`. Hay que
  decidir entre documentarlo o agregar una conversión.

---

## Historial de sesiones

- 2026-11-12: Revisión completa (solo lectura). Creados `dev/REVISION_2026-11-12.md` y `dev/TAREAS.md`.
- 2026-11-12: Aplicado #1 en `src/spacetime/Kerr/KerrSchildCoordinates.jl` (constructores explícitos: `{T}(M,a)` con validación por `throw`, posicional `(M::T, a::T)`, keywords `(; M, a)`, fallback `(::Real, ::Real)` con error claro). Se mantiene `KerrSchildCoordinates(M=1.0, a=0.5)`. Test existente OK con `julia --project=. test/runtests.jl`: 3/3 pass, |∇g| máx ~1.7e-16, 0 alocaciones. Sin cambios en tests.
- 2026-11-12: README reescrito (estructura, diagramas de carpetas/includes/flujo/tipos, convenciones, sección Pendientes). Al cambiar tareas, mantener sincronizada la sección "Pendientes" del README con este archivo.
- 2026-11-12: Agregado Bloque 6 (#17–#21, tests de validación de AD y métricas) a pedido del usuario. Solo registrado, no implementado.
- 2026-11-12: Commit `fcd4edc` en la rama `revision-2026-11-12` (constructor #1, README, dev/). Mergeado a `main` (fast-forward).
- 2026-11-12: Push a GitHub desde WSL (`928dc13`).
- 2026-11-13: CI → job Documentation fallaba desde 2026-10-19 (tests OK en 1.10/1.12/pre). Causa: nombre viejo `RayTracing` tras renombrar a `RayTracingGR`. Corregido en docs/Project.toml, docs/make.jl (incl. `deploydocs` repo), docs/src/index.md, CI.yml (doctests), badges del README y CITATION.bib. Sin build local de docs (no autorizado). Pendiente tras el push: verificar CI y activar GitHub Pages (Settings → Pages → `gh-pages`). Manifests locales con `[[deps.RayTracing]]` (ignorados por git) → regenerar.
- 2026-11-13: Commit `a5816ba` + push (WSL). CI: job Documentation ✅ (primera vez desde 2026-10-19); docs publicadas en https://mabrudsky.github.io/RayTracingGR.jl/dev/ (GitHub Pages ya estaba activo). Manifests locales regenerados: raíz (entrada huérfana eliminada, versiones sin cambios) y docs/ (`Pkg.rm` por UUID + `Pkg.develop`). El PR #5 de Dependabot (Documenter 1.20) debería pasar ahora tras rebase.
- 2026-11-13: #2 resuelto con opción A (propuesta del usuario: `GeodesicEquationsVacuum` ya indica vacío, `model` era redundante). Cambios en `src/RayTracing_types.jl`, `src/configuration/config_types.jl`, `src/propagate/ensemble.jl`. Test 3/3 OK; chequeo manual (no agregado al repo): `Configuration` y `Ensemble_Problem` se construyen; `IntegrationParameters` isbits, 16 bytes. README y revisión actualizados.
- 2026-11-13: #3 redefinido: solo reubicar `AbstractCoordinate`; `topology` se queda (futuros sistemas de coordenadas + callbacks).
- 2026-11-13: Discutido diseño "todo genérico desde la métrica". Decisión final: patrón `christoffel` para cada magnitud, implementado a pedido; se descartó el Bloque 7 planificado (#22–#26).
- 2026-11-13: #3 aplicado en `src/spacetime/spacetime_types.jl`. Test 3/3 OK; chequeo manual (no agregado al repo): `CartesianCoordinate() isa AbstractSpacetime == false`, `KerrSchildCoordinates` sigue isbits con `topology`, `Configuration`/`Ensemble_Problem` OK, y `Configuration(spacetime = CartesianCoordinate(), ...)` ahora da `MethodError`. Commit de #2 + #3 + documentación.
- 2026-11-13: Commit `cf75af8` (#2, #3, docs) — sin push.
- 2026-11-13: #4 aplicado. `equations.jl`: firmas `SVector{8,T}` / `SVector{16,T}`. `ensemble.jl`: `state_length` por ecuación + chequeo en `Ensemble_Problem`. Test 3/3 OK. Chequeo manual (no agregado al repo): combinaciones correctas → `EnsembleProblem`; Parallel+8 y Geodesic+16 → `DimensionMismatch` claro; llamada directa con largo incorrecto → `MethodError`. RHS sin alocaciones (`@btime`: geodésica 139 ns, transporte paralelo 234 ns, 0 bytes). Nota: medir `@allocated` en scope global da falsos positivos (80/144 B); medir dentro de función o con `@btime $x`.
- 2026-11-13: Push de `cf75af8` y `edd944e` (WSL).
- 2026-11-13: #5 aplicado (`numtype` + chequeo en `Ensemble_Problem`). Verificación completa de #1–#5 OK (ver tabla en Bloque 1). Bloque 1 reemplazado por resumen en tablas (aquí y en README). Bloque 1 completo.
- 2026-11-13: README: convenciones en LaTeX (métrica de Kerr-Schild completa), causa del #1 explicada con tablas, guía "Agregar un nuevo espacio-tiempo" incluye `numtype`. CI de `edd944e` ✅.
- 2026-11-13: #12 y #13 aplicados. `Pkg.resolve()` (Manifest local sin `DifferentialEquations`/`OrdinaryDiffEq`; SciMLBase 3.50.2). `Pkg.test()` 3/3 OK, 0 alocaciones. Chequeo manual: `Ensemble_Problem` → `SciMLBase.EnsembleProblem`; `DifferentialEquations` no se carga. Falta #14.
- 2026-11-13: #14 aplicado. `Pkg.resolve()` + `Pkg.test()` 3/3 OK, 0 alocaciones. Chequeo manual: `KA.Backend === KernelAbstractions.Backend`; `Configuration` por keywords con `CPU()` OK (Float64 geodésica y Float32 transporte paralelo → `EnsembleProblem`); backend inválido → `MethodError`; campo faltante → `UndefKeywordError`; `IntegrationParameters` isbits. `Parameters` ya no se carga. Bloque 2 completo.
- 2026-11-13: README: Bloque 2 documentado con tablas (como el Bloque 1). Nuevo estilo fijado por el usuario: `#` secciones, `##` subsecciones, bloques de Pendientes como desplegables `<details>` con título en negrita. Commit del Bloque 2 + push (WSL). Pendiente menor: la sección Tests del README todavía muestra `test/runtests.jl` (ya no funciona tras #13).
- 2026-11-13: README sección Tests: se quitó `julia --project=. test/runtests.jl` (no funciona tras #13); queda solo `Pkg.test()`.
- 2026-11-13: Reorganización de la documentación: README para usuarios (instalación, uso, convenciones, principios, estructura del proyecto con sus diagramas, citar, licencia); `CONTRIBUTING.md` nuevo con agregar espacio-tiempo y tests; los Bloques (desplegables) y las propuestas pasaron de README a este archivo, que ahora es el único lugar de pendientes (ya no hay que sincronizar con el README). `dev/` se queda en el repositorio público.
- 2026-11-13: Sección "Cómo citar" oculta en el README (comentario HTML). Email corregido a `@gmail.com` en `CITATION.bib`, `LICENSE`, `Project.toml` y `docs/make.jl`; versión de `CITATION.bib` → `v0.1.0`. Commit + push.
- 2026-11-13: #9 aplicado (`rhs` + un solo `Ensemble_Problem`; tipos concretos quedan en `ensemble.jl`). `Pkg.test()` 3/3 OK. Chequeo manual: `@inferred Ensemble_Problem` OK para las dos ecuaciones, `prob.f.f` es la función correcta, `prob_func` arma `SVector{N}`; largo incorrecto → `DimensionMismatch`.
- 2026-11-13: #10 aplicado (`kerr` → `Kerr`, imports/exports limpios, `KerrSchildCoordinates` sin exportar a propósito). `Pkg.test()` 3/3 OK. Chequeo manual: `Kerr` exportado, `KerrSchildCoordinates` no queda suelto, `kerr` ya no existe, `metric`/`christoffel` funcionan con `Kerr.KerrSchildCoordinates`.
- 2026-11-13: #11 aplicado (fallback `christoffel` para `AbstractSpacetime`, se borra el método de Kerr, `ChristoffelTag` sin abstracto). `metric_inverse` genérico postergado (tarea nueva). `Pkg.test()` 3/3 OK. Chequeo manual: Kerr usa el método genérico, Γ idéntico a `_christoffel_ForwardDiff` en Float64 y Float32, 0 alocaciones en `christoffel` y en el RHS de la geodésica. Nota de medición: `@allocated` con un alias global no constante (`R = RayTracingGR`) da 192 B falsos; usar `const`. Bloque 3 completo.
- 2026-11-13: #6 descartado por legibilidad (medición registrada en el Bloque 4).
- 2026-11-13: #7 aplicado (`Val(4)` + comentario en `_christoffel_ForwardDiff`). `Pkg.test()` 3/3 OK; tipo inferido correcto y 0 alocaciones en Float64/Float32.
- 2026-11-13: #8 parte 2 aplicada (chequeo `KA.get_backend(initial_data) isa KA.CPU`). `Pkg.test()` 3/3 OK. Chequeo manual: `Matrix`, `view` y `transpose` aceptados; arreglo con backend GPU (simulado) → `ArgumentError`. Parte 1 movida a la tarea del backend/`solve`. Bloque 4 completo.
- 2026-11-13: Bloque 6 pasado a desplegable junto a los Bloques 1–5, con notación LaTeX; se quitó la tarea ya cumplida "Continuar con el Bloque 2".
- 2026-11-13: #15 aplicado. `Pkg.test()` 54/54 OK (antes 3). Benchmark: `julia --project=benchmark benchmark/benchmarks.jl` da los mismos tiempos (christoffel ~66 ns, 0 alocaciones).
- 2026-11-13: Dependencias `OrdinaryDiffEqTsit5` (compat `2.1`, instalada 2.1.5) y `OrdinaryDiffEqVerner` (compat `2.4`, instalada 2.4.2) agregadas (opción A: mismos métodos en CPU y GPU). Todavía sin código que las use (tarea del `solve`). Medido el costo por paso (tabla en esa tarea). `Pkg.test()` 54/54 OK.
- 2026-11-16: #16 partes 2, 3 y 4 aplicadas (borrados `src/Document/` y `utils_config_path.jl`; `k` → `spacetime` en `_christoffel_ForwardDiff`). README actualizado (árbol y diagrama). Parte 1 (callback) en espera de las consideraciones del usuario.
- 2026-11-16: Métrica de Kerr en Boyer-Lindquist (pedido del usuario): `src/spacetime/Kerr/BoyerLindquistCoordinates.jl` con struct `BoyerLindquistCoordinates{T}` (topology `SphericalCoordinate`), misma estructura que Kerr-Schild (constructores, `numtype`, auxiliar `_Σ_Δ`, `metric` y `metric_inverse` componente a componente). Tests nuevos: `christoffel_tests_BoyerLindquistCoordinates.jl` (∇g = 0, tolerancia relativa a max|g| porque g_φφ ~ r²) y `boyer_lindquist_tests.jl` (constructores, isbits, 0 alocaciones, g·g⁻¹ = I, det g = −Σ² sin²θ, igual a Kerr-Schild transformada con error ~1e-15, límite a = 0 = Schwarzschild). `LinearAlgebra` agregado a los paquetes de test. `Pkg.test()` 96/96 OK. README actualizado (estado, uso, convenciones, fórmula, árbol, diagrama, jerarquía).
- 2026-11-16: `coordinate_radius(spacetime, point)` agregado en cada métrica (Kerr-Schild: radio de Kerr r; Boyer-Lindquist: point[2]), declarado en spacetime.jl y exportado. Tests: eje, ecuador, punto general, mismo r en KS y BL, 0 alocaciones. `Pkg.test()` 110/110 OK. Experimento de callbacks registrado en #16 parte 1.
- 2026-11-16: Corte del púlsar implementado con `ContinuousCallback` + `terminate!` (`PulsarTermination`, `termination_condition`, `termination_callback`), igual para CPU y GPU. `Pkg.test()` 138/138 OK (incluye integración en CPU y en el kernel de GPU sobre la CPU). Falta probar en la A30.
- 2026-11-16: Nombres del corte cambiados a pedido del usuario: `AbstractTermination` → `AbstractRegion`, `PulsarTermination` → `PulsarRegion`, `termination_condition` → `region_condition`, `termination_callback` → `boundary_callback`. Uso: `boundary_callback(PulsarRegion(R_in = 5f0, R_out = 50f0))`.
- 2026-11-16: DiffEqGPU actualizado a 3.21.6 (compat `3.21`); `Pkg.test()` 138/138 OK. Creado `test/gpu/` (Project.toml con CUDA + `callback_gpu.jl`) para probar `boundary_callback` en la A30: alocaciones en el kernel, escala de rayos, comparación con CPU y alternativa Discrete + interp. Probado en CPU. README y CONTRIBUTING actualizados.
- 2026-11-16: A30: fallaron ContinuousCallback y la alternativa Discrete del script ("Out of dynamic GPU memory", 664 B). Causa: escape del integrador (falta de `@inline`; #207/#219 de DiffEqGPU). `boundary_callback(region, backend|configuration)` ahora elige: CPU → ContinuousCallback, GPU → DiscreteCallback + bisección `@inline` (sin escape: 636 B/rayo como la base). `Pkg.test()` 144/144. `test/gpu/callback_gpu.jl` actualizado; falta confirmarlo en la A30.
- 2026-11-16: Instalación con `Pkg.add(url=...)` fallaba en un entorno con `PlotlyJS` (reportado por el usuario). Causa: el compat `DiffEqGPU = "3.21"` puesto hoy; DiffEqGPU ≥ 3.17 exige `Parameters` 0.13.1, y con eso `PlotlyBase` (de `PlotlyJS`) no tiene versión posible. Solo DiffEqGPU ≤ 3.16 convive con `PlotlyJS`. Compat bajado a `DiffEqGPU = "3.16"`. Verificado: el entorno del usuario (PlotlyJS + DataFrames + Parameters) instala RayTracingGR con DiffEqGPU 3.16.1; los 144 tests pasan con DiffEqGPU 3.16.1 y con 3.21.6; el callback de GPU no escapa con 3.16.1 (igual que la referencia). (Se agregó y luego se quitó del README una recomendación de entorno propio: el usuario quiere que funcione en el entorno global.) Formato nuevo, más claro, de la salida de `test/gpu/callback_gpu.jl`.
- 2026-11-16: Prueba en la A30 OK con `boundary_callback(region, CUDABackend())` (10⁶ rayos, sin alocaciones en el kernel, igual que la CPU). Tarea para 2026-11-17: reordenar `src/propagate/Callback/` (no es modular). Documentación revisada: jerarquía de tipos del README con `AbstractRegion`/`PulsarRegion`, descripción de los tests de callback en CONTRIBUTING, estado del #16.
- 2026-11-17: `src/propagate/Callback/` reordenado según el patrón de `spacetime/` (decisiones del usuario: `AbstractRegion` sigue en `propagate_types.jl`, regiones sin `module`, código repetido CPU/GPU aceptado porque nunca se usan los dos a la vez, tests sin cambios). `callback.jl` = índice con funciones genéricas vacías; `Region/PulsarRegion.jl`; `boundary_callback_cpu.jl`; `boundary_callback_gpu.jl` (código idéntico al anterior). `Pkg.test()` 144/144 OK. README: árbol y diagrama actualizados. Commit `65730b6` + push (WSL).
- 2026-11-19: `propagate` (tarea del backend). Revisado el `solve` de Skylight-Pulsar (`Propagate/Utils_propagate.jl`): se respeta su estructura (CPU/GPU separados, `adaptive = true`, `save_everystep = false`, `batch_size = 50_000` en GPU, sin `dt`), con tolerancias nuevas. Mediciones fuera del repo (kernel de GPU sobre la CPU, púlsar KS a = 0.1 y 0.9): tolerancia `5 eps(T)`; CPU Float64 `Vern9`; GPU Float32 `GPUTsit5` (misma precisión que `GPUVern7`, `GPUVern9` peor); `Vern9` en Float32 deja rayos hasta 3.5e-3 del borde; paso de Newton en el callback de GPU (corte de ~9 a 1–3 ulp). Todo en `dev/PROPAGATE_2026-11-19.md`. `Pkg.test()` 166/166. README: uso de `propagate`, árbol y diagramas. Commit `d4d50c6` + push (WSL).
- 2026-11-19: Prueba de `propagate` en la A30 con `test/gpu/propagate_gpu.jl`: todo OK (sin memoria en el kernel; 10⁶ rayos con 0 sin cortar y ≤ 3 ulp del borde; coincide con CPU Float64). La sesión de Jupyter vio 6 GiB de la A30.
- 2026-11-19: #21 hecho (`test/propagate/constants_of_motion_tests.jl`, 182/182). Benchmark nuevo `benchmark/integration_step.jl` (decisiones del usuario: desglose por niveles, barras, CairoMakie; entorno `benchmark/` + CairoMakie, OrdinaryDiffEqVerner, SciMLBase, KernelAbstractions, Printf) y gráfico `benchmark/integration_step.png` en la sección nueva "Rendimiento" del README. Medido (Ultra 7 155H, 22 hilos, Float64, KS a = 0.9): metric 8 ns, metric_inverse 9 ns, christoffel 79 ns; f(u) 105 / 192 ns (geodésica / transporte); paso de Vern9 1.8 / 2.8 µs; paso en propagate 4.7 / 6.0 µs (1 rayo) y 1.3 / 1.8 µs por rayo con 22 hilos. Exportados `Configuration`, `GeodesicEquationsVacuum`, `ParallelTransportEquationsVacuum` (pedido del usuario: el prefijo solo para el espacio-tiempo, `Kerr.KerrSchildCoordinates`). `propagate` también acepta los argumentos con nombre (`propagate(configuration = ..., initial_data = ..., region = ...)`), como `Configuration`; ejemplo del README con los campos alineados. Tests 184/184. Sin commit.
- 2026-11-19: `benchmark/integration_step.jl` rehecho a pedido del usuario (el desglose por niveles confundía): ahora mide, dado un estado u_n, el costo de obtener u_{n+1} (un paso completo de Vern9 con control del error y chequeo del borde, igual que en la simulación), repitiendo `step!` desde el mismo u_n con @benchmark en 7 estados de un rayo del púlsar (KS a = 0.9). Con cargador: geodésica 4.3–4.8 µs por paso (5 corridas), transporte paralelo 5.9–6.0 µs; trayectoria de ~73 pasos ≈ 0.33 ms; costo fijo de `propagate` ≈ 18 µs por llamada. El costo no depende del estado ni del paso. Gráfico y sección "Rendimiento" del README actualizados. Sin commit.
- 2026-11-19: Región de disco `AccretionDiskRegion(R_min, R_max, R_in, R_out)` (pedido del usuario, para la comparación con Skylight; compatible con GPU). Diseño: `region_condition` = $(r - R_{\min})(R_{\max} - r)\,z$ cambia de signo en cada superficie de corte; función nueva `stops_at_boundary` (por defecto `true`) decide si el cruce detiene el rayo (en el plano solo dentro del disco). `coordinate_z` (z = r cos θ) en KS y BL. Callback CPU: `affect!` con `stops_at_boundary`. Callback GPU: condición pasa de "c ≤ 0" a cambio de signo entre `uprev` y `u`; si el cruce no corta, no toca el integrador. Tests: `test/propagate/disk_region_tests.jl`; `test/gpu/propagate_gpu.jl` parte [4] (disco en la A30, sin probar todavía en GPU real). README: sección "Regiones: dónde se corta cada rayo". Tarea abierta para revisar la implementación. Sin commit.
- 2026-11-19: Comparación con Skylight (`D:\Famaf\Fisica\Postgrado\Ray-Tracing-Spin-GRG\Comparacion_Skylight_RayTracingGR\`, informe en su README). Skylight local (`D:\Famaf\My_Package\Skylight.jl`) adaptado a SciMLBase 3 / OrdinaryDiffEq 7 (respaldo en `Skylight.jl_respaldo_2026-11-19`): reexport de VCABM y Ensemble*, `prob_func(prob, ctx)` / `output_func(sol, ctx)` con `sol.u[end]`, `event_triggered` en los `affect!` de `VectorContinuousCallback` (SciMLBase 3 pasa un vector de direcciones), 2 tests. Entorno común con las dos librerías. Resultado con las mismas versiones (Kerr BL a = 0.6, 10⁴ rayos, disco, Vern9 1e-13, 8 hilos): Skylight 3.05 s / 6.55 GiB, RayTracingGR 3.18 s / 0.62 GiB, misma precisión y mismos rayos. Christoffel 69 vs 38 ns; paso 5.4 vs 4.9 µs. Con versiones distintas parecía 1.3–1.8 veces más lento: el mismo Skylight es 1.25 veces más lento con SciMLBase 3. Tareas nuevas: profiling, Christoffel analítico opcional.
- 2026-11-19: Preparación para otras GPUs (pedido del usuario, por la MacBook Pro M2): (1) `propagate` da `ArgumentError` claro si se usa Float64 con un backend de GPU sin Float64 (`KernelAbstractions.supports_float64`; Metal y algunas Intel), en `solve_gpu.jl`, con test (`NoFloat64GPUBackend`); (2) `test/gpu/propagate_gpu.jl` generalizado: `GPU=cuda|amdgpu|oneapi|metal` (por defecto metal en macOS y cuda en el resto), un entorno por GPU (`test/gpu/`, `amdgpu/`, `oneapi/`, `metal/`) y un `backend_*.jl` con backend, nombre, memoria y chequeo de memoria del kernel; si algo no anda en esa GPU, imprime "could not be checked" y sigue. Probado sin GPU (avisa y termina) y con un backend falso sobre la CPU (corren las 4 partes). AMD, Intel y Apple sin probar en GPU real. `.gitignore`: `/test/gpu/*/Manifest*.toml`. Tests 229/229. Tareas nuevas: Mac M2, AMD/Intel. Sin commit.
- 2026-12-06: README: introducción reescrita por el usuario (CPU y GPU, transporte paralelo); el cálculo del horizonte de eventos queda como pendiente (no "no es local"). Commit `a75dd26`.
- 2026-12-06: `CPU()` exportado desde RayTracingGR (el usuario no carga KernelAbstractions; los backends de GPU ya los exportan CUDA.jl, AMDGPU.jl, Metal.jl y oneAPI.jl). Ejemplo del README completo con `initial_data` como matriz `Float64` (`hcat` de 4 rayos nulos), probado tal cual. Commit `43b2e1a` + push (WSL).
- 2026-12-06: Imports por nombre de KernelAbstractions y SciMLBase (sin `KA.` ni `SciMLBase.` en `src`) y campos copiados a variables locales antes de usarlos (pedido del usuario).
- 2026-12-06: Callbacks rehechos al estilo DifferentialEquations.jl (pedido del usuario: rapidez, claridad, modularidad). Cada región en `Callback/Region/` define sus superficies (`inner_boundary`, `outer_boundary`; el disco además `equatorial_plane` y `on_disk`) y sus `condition`/`affect!`: CPU con `VectorContinuousCallback` + `terminate!` (en SciMLBase 3, `affect!(integrator, events)` recibe un vector con ±1 por superficie cruzada); GPU con `DiscreteCallback` + `move_to_crossing!` (bisección + paso de Newton con `Dual.(x, k)`, sin funciones anidadas). En GPU, el cruce del plano solo se mira si el rayo está sobre el disco. La región viaja en `p` (`IntegrationParameters(spacetime, region)`, `Ensemble_Problem(configuration, initial_data, region)`). Borrados `boundary_callback_cpu.jl`, `boundary_callback_gpu.jl`, `region_condition`, `stops_at_boundary`. Tests 228/228. Commit `e5f7926`.
- 2026-12-06: Comparación con Skylight repetida (mismas condiciones, Chrome cerrado; Kerr BL a = 0.6, 10⁴ rayos, disco, Vern9 1e-13, 8 hilos): Skylight 3.75 s / 6.55 GiB, RayTracingGR 3.35 s / 0.77 GiB (1.12 veces más rápido), mismos rayos, estado final igual hasta 1.0e-14 (mediana). N2 (un paso): 5.6 vs 4.8 µs. La memoria subió de 0.62 a 0.77 GiB: `Profile.Allocs` muestra que sale de DiffEqBase (`find_first_continuous_callback` llama con `invokelatest` y resultado `Any`; con `VectorContinuousCallback` devuelve un `SubArray`), ~80 B por paso; el usuario decidió dejarlo. Los scripts de `raytracinggr/` del proyecto de comparación se adaptaron (sin commit: proyecto local); su README tiene todavía los números del 2026-11-19.
- 2026-12-06: `AccretionDiskRegion(R_in, R_out, R_disk_in, R_disk_out)` (pedido del usuario): `R_in` / `R_out` son los límites de integración como en `PulsarRegion` (antes `R_min` / `R_max`) y `R_disk_in` / `R_disk_out` los bordes del disco (antes `R_in` / `R_out`). README: regiones explicadas en listas por región, sección "Cómo funciona" nueva, CONTRIBUTING. Tests 228/228; comparación con Skylight sin cambios en los resultados. Commit `9fce99b`.
- 2026-12-06: "Rendimiento" del README actualizado con el callback nuevo y dos tolerancias (`benchmark/integration_step.jl` mide 5ε y 1e-13): geodésica 4.7 / 4.8 µs por paso (73 / 36 pasos), transporte paralelo 6.2 / 6.2 µs (68 / 34 pasos); costo fijo de `propagate` ≈ 20 µs. Árbol de "Carpetas y archivos" con desplegables por carpeta (y por subcarpeta en `src/` y `test/`). Commit `e0d9189`; push de `e5f7926`, `9fce99b` y `e0d9189` (WSL).
- 2026-12-06: Investigación de las diferencias con Skylight (scripts en el scratchpad, no en la carpeta de la comparación). (1) `Skylight.integrate` no pasa `save_everystep = false`: guarda todos los pasos (6.55 GiB, GC 22 % con 8 hilos); comparando "guardando lo mismo" (solo el estado final) Skylight era 1.25 veces más rápido. (2) Misma cantidad de pasos en las dos (1.81e6 aceptados). (3) Con el callback continuo, `Vern9` hace 26 evaluaciones de f por paso (16 etapas + 10 para la interpolación), en las dos librerías: el costo de f se multiplica por 26. (4) La diferencia era f: Christoffel por AD (≈ 26 ns más) y la contracción (`sum(Γ[:, :, λ] .* kkT)`, ≈ 10 ns más); la cantidad de componentes del callback casi no influye (explicación anterior errónea, corregida). Con 8 hilos los tiempos absolutos varían mucho entre corridas (posible calentamiento, no verificado): solo valen corridas intercaladas. `interp_points = 0` probado y descartado por el usuario (queda en 10). Regla nueva del usuario: la carpeta de la comparación solo se toca para adaptarla a dependencias o a la interfaz de RayTracingGR.
- 2026-12-06: Commit `a017d88` + push (WSL). (1) `equations.jl`: Γk[λ] = Γ[:, :, λ] * k una sola vez, y `dot` para k, ex, ey (Γ simétrico; Γ se sigue armando completo, no es el #6 descartado): f del transporte 127 → 72 ns, geodésica 74 → 71 ns; `dot` revisado para GPU (LLVM en Float32 sin runtime ni memoria). LinearAlgebra pasa a dependencia (compat "1", fuera de `[extras]`). (2) `equatorial_coordinate` (exportada): z en Kerr-Schild, `T(π / 2.0) - θ` en Boyer-Lindquist (pedido del usuario: sin enteros); `equatorial_plane` la usa en lugar de `coordinate_z`. (3) `radial_boundary` $= (r - R_{\text{in}})(R_{\text{out}} - r)$ en las dos regiones (lo que había pedido el usuario; disco 2 componentes, púlsar 1), en lugar de `inner_boundary` / `outer_boundary`. Tests 233/233. "Rendimiento" del README: transporte paralelo 6.2 → 4.8 µs por paso, geodésica 4.7; 26 evaluaciones de f por paso; costo fijo de `propagate` entre 1 y 30 µs (no se puede medir mejor restando tiempos de ≈ 330 µs).
- 2026-12-06: Comparación con Skylight rehecha con `a017d88` (proyecto local, sin commit): corridas intercaladas guardando lo mismo, RayTracingGR 1.12 veces más rápido con 8 hilos (2.14 contra 2.38 s) y 1.04 con 1 hilo; N0 64 contra 35 ns, N1 76 contra 88 ns, N2 4.2 contra 4.7 µs. Su README: recuadro "transporte paralelo, no la geodésica sola", niveles N0–N3 corregidos (N2 = 26 evaluaciones de f), 9.1, 9.2 y próximos pasos. Manifest de `entorno_comun/` resuelto (solo agrega LinearAlgebra a las dependencias de RayTracingGR; respaldo del anterior en el scratchpad). CSV de `datos/` regenerados.
- 2026-12-09: Tests de GPU dentro de `Pkg.test()` (pedido del usuario: que cualquiera los corra con la librería instalada, de la forma estándar, sin elegir la GPU). `Project.toml`: CUDA, AMDGPU, oneAPI y Metal como dependencias de test (`[extras]`/`[targets]`, con compat). `test/gpu/gpu_tests.jl` (incluido desde `runtests.jl`) carga Metal en macOS y CUDA/AMDGPU/oneAPI en el resto, toma la primera GPU que funciona e incluye su `backend_*.jl` (`gpu_backend`, `gpu_name`, `device_llvm`); sin GPU, los saltea. Scripts pasados a `@testset`: `propagate_gpu_tests.jl` (memoria, 10⁴ y 10⁵ rayos a ≤ 3 ulp, CPU Float64, disco) y `callback_gpu_tests.jl`. Borrados: entornos de `test/gpu/` (Project/Manifest, `amdgpu/`, `oneapi/`, `metal/`), `propagate_gpu.jl` y `callback_gpu.jl`. En la notebook (Windows, Intel Arc, oneAPI.jl): 234 tests de CPU OK, los 8 de GPU con `gpu_malloc` desde `move_to_crossing!` (tarea abierta). CONTRIBUTING y README actualizados. Sin commit.
- 2026-12-09: Arreglos de los callbacks de GPU encontrados con los tests en la Intel Arc. (1) `move_to_crossing!` ya no usa `change_t_via_interpolation!` de DiffEqGPU (`Int(round(...))` → `InexactError` → `gpu_malloc`, no compila en Intel ni Apple); la bisección pasa a `crossing_time(integrator, surface, t_in, t_out)`. (2) Disco: `condition_disk_gpu` evaluaba `on_disk` al final del paso y no en el cruce del plano: perdía rayos cerca de los bordes del disco (34 de 2000 distintos de CPU Float64, también con el kernel en CPU). Ahora busca el cruce con `crossing_time` cuando el plano se cruza. Costo medido (corridas intercaladas, GPU Intel, 2·10⁴ rayos): disco +3–4 %, púlsar igual. (3) Detección de rayos rasantes probada y descartada por costo (tarea abierta). Primera corrida de mediciones con 10⁵ rayos tildó la PC (probablemente memoria: la Intel Arc usa la RAM del sistema); se midió con 2·10⁴ y `GC.gc()` entre repeticiones. `Pkg.test()` 247/247 en la notebook con la Intel Arc. Sin commit.
- 2026-12-09: `Pkg.test("RayTracingGR")` en la A30 con `78455c3`: 247/247 (CUDA.jl 6.3.1, bajado por la cadena KernelAbstractions 0.9 → LLVM.jl 9; aviso inofensivo de DiffEqGPU por cargar CUDAExt y AMDGPUExt juntos). CI de `78455c3`: falla solo `pre` (Julia 1.14.0-beta2: LLVM.jl 9.13.2 sin LLVMExtra para LLVM 23, GPUCompiler no precompila); 1.10 y 1.12 OK. Se agrega `continue-on-error` para `pre` en CI.yml; tarea abierta para cuando DiffEqGPU admita KA 0.10.
- 2026-12-09: `CartesianCoordinate` y `SphericalCoordinate` exportados (pedido del usuario: que el espacio-tiempo se muestre con `SphericalCoordinate()` y no `RayTracingGR.SphericalCoordinate()`) y movidos de `spacetime_types.jl` (solo abstractos) a `src/spacetime/coordinates.jl`. README actualizado. Tests 247/247 (Intel Arc). Sin commit.
- 2026-12-09: Sección "Rendimiento" del README rehecha (pedido del usuario: la comparación con Skylight tiene que ser con la misma tolerancia, y RayTracingGR con las dos tolerancias va aparte). Dos subsecciones. (1) "RayTracingGR con las dos tolerancias": tabla con columnas $5\varepsilon$ / $10^{-13}$ y fila de error (2.8e-14 / 2.8e-13 contra 3.6e-12 / 2.0e-11, del escenario de la comparación con Skylight). `benchmark/integration_step.jl` con un segundo panel: la trayectoria completa = pasos × mediana del paso (el usuario no entendía por qué el gráfico no mostraba que $5\varepsilon$ tarda más). Remedido con Chrome cerrado: geodésica 4.6 / 4.8 µs (72 / 35 pasos → 0.33 / 0.17 ms), transporte paralelo 4.7 / 4.9 µs (68 / 33 pasos → 0.32 / 0.16 ms). (2) "Comparación con Skylight (misma tolerancia)": tabla y gráfico nuevo `benchmark/skylight_comparison.png` (un paso, simulación completa con 8 y 1 hilo) con los datos ya medidos el 2026-12-06 (`a017d88`), sin volver a medir Skylight. El script que hace ese gráfico quedó en el scratchpad (no en el repo ni en la carpeta de la comparación): el gráfico no se puede regenerar desde el repo. El encabezado de `integration_step.jl` todavía dice "1e-13 (Skylight)". Commit `76cc4a3` + push (WSL).
