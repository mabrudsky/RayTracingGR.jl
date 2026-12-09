# Contribuir a RayTracingGR.jl

Guía para colaboradores: cómo agregar un espacio-tiempo y cómo correr los tests. La guía de uso y la
estructura del proyecto (carpetas, carga de archivos, flujo de un rayo y jerarquía de tipos) están en el
[`README.md`](README.md#estructura-del-proyecto).

Las tareas pendientes, el historial de cambios y la revisión de código están en
[`dev/TAREAS.md`](dev/TAREAS.md) y [`dev/REVISION_2026-11-12.md`](dev/REVISION_2026-11-12.md).

---

# Agregar un nuevo espacio-tiempo (patrón actual)

1. Crear `src/spacetime/<Familia>/<Familia>.jl` con un `module <Familia>` (nombre en CamelCase, como
   `Kerr`), que importe desde `..RayTracingGR` solo los tipos y funciones que use, y con `import` las
   funciones `metric`, `metric_inverse`, `numtype` y `coordinate_radius` (para agregarles un método).
2. En un archivo aparte, definir el struct (isbits, parametrizado en `T<:Union{Float32,Float64}`) y
   los métodos `metric(st, x::SVector{4,T})`, `metric_inverse(...)`,
   `numtype(::MiEspacioTiempo{T}) where {T} = T` y `coordinate_radius(st, x)`, con el radio propio
   de ese sistema de coordenadas (por ejemplo, en Boyer-Lindquist es `x[2]`; en Kerr-Schild, el radio
   de Kerr $r$). `coordinate_radius` se usa para los cortes de la integración. `metric` tiene que aceptar un `T` genérico, porque
   recibe números `Dual`. `christoffel` no se escribe: el método genérico lo calcula siempre derivando `metric`
   con diferenciación automática. `Ensemble_Problem` usa `numtype` para comprobar que la precisión coincida
   con la de `u0`.
3. Incluirlo en `src/spacetime/spacetime.jl` y exportar el **submódulo** desde `src/RayTracingGR.jl`
   (`export <Familia>`). El submódulo no exporta nada: los tipos se usan siempre con el nombre de la
   familia adelante, por ejemplo `Kerr.KerrSchildCoordinates(M = 1.0, a = 0.9)`.

---

# Tests

```julia
using Pkg
Pkg.test("RayTracingGR")                         # con la librería instalada
```

```bash
julia --project=. -e "using Pkg; Pkg.test()"     # desde la carpeta del proyecto
```

Si la computadora tiene una GPU que funciona, los mismos comandos corren además los tests en esa GPU
(ver [Prueba en GPU](#prueba-en-gpu)).

| Archivo | Qué comprueba |
|---|---|
| `test/metric/christoffel_tests_KerrSchildCoordinates.jl` | Que la derivada covariante de la métrica se anule (∇g = 0) en tres puntos, en Float64 y Float32. Con eso comprueba que `metric_inverse` sea la inversa de `metric` y las convenciones de índices de `christoffel`. |
| `test/metric/kerr_schild_tests.jl` | Constructores de `KerrSchildCoordinates` (y sus errores); que todo sea isbits y que `metric`, `metric_inverse`, `christoffel` y `coordinate_radius` no aloquen memoria, en Float64 y Float32; que `coordinate_radius` dé el radio de Kerr $r$ (eje, ecuador y punto general). |
| `test/metric/christoffel_tests_BoyerLindquistCoordinates.jl` | ∇g = 0 en Boyer-Lindquist (Float64 y Float32), con tolerancia relativa al tamaño de la métrica. |
| `test/metric/boyer_lindquist_tests.jl` | Constructores, isbits y cero alocaciones; $g\,g^{-1} = I$; $\det g = -\Sigma^2\sin^2\theta$; igual a Kerr-Schild transformada; mismo `coordinate_radius` en los dos sistemas; límite $a = 0$ (Schwarzschild). |
| `test/propagate/ensemble_tests.jl` | Los chequeos de `Ensemble_Problem` (largo de `u0`, precisión, filas y tipo de `initial_data`, `initial_data` en la CPU) y que las ecuaciones no aloquen memoria. |
| `test/propagate/callback_tests.jl` | `PulsarRegion` (constructores, isbits, superficie `radial_boundary` en Kerr-Schild y Boyer-Lindquist) y el corte con `boundary_callback(region, backend)`: con `CPU()` devuelve un `VectorContinuousCallback` y con un backend de GPU un `DiscreteCallback` (isbits). Rayos integrados con `Tsit5` + la versión de CPU y con `GPUTsit5` en `EnsembleGPUKernel(CPU())` + la versión de GPU (el código del kernel de GPU, ejecutado en la CPU); todos terminan en $R_\text{in}$ o $R_\text{out}$ y los dos dan el mismo estado final; el kernel de GPU deja cada rayo a $\leq 3$ ulp del borde (paso de Newton). |
| `test/propagate/disk_region_tests.jl` | `AccretionDiskRegion`: constructores y errores; `coordinate_z` en Kerr-Schild y Boyer-Lindquist; signos de las superficies (`radial_boundary`, `equatorial_plane`) y dónde el plano detiene el rayo (`on_disk`); callback de CPU `VectorContinuousCallback` y de GPU isbits. Cuatro rayos de resultado conocido (pega en el disco, cruza el plano afuera del disco y escapa por debajo, cae a $R_{\text{in}}$, escapa por arriba) en CPU y en el kernel de GPU ejecutado en la CPU, Float64 y Float32. |
| `test/propagate/solve_tests.jl` | `propagate`: valores por defecto (`Vern9` en CPU, `GPUTsit5` en GPU, tolerancia $5\,\varepsilon_T$); CPU Float64 con `Vern9` (borde $< 10^{-10}$, condición nula $< 10^{-12}$); Float32 con `Tsit5`; cambio de algoritmo y opciones; errores por algoritmo incompatible con el backend u opciones internas. |
| `test/propagate/constants_of_motion_tests.jl` | Cadena completa (métrica → Christoffel → ecuaciones → solver → callback): $g_{\mu\nu}k^\mu k^\nu = 0$, $E = -k_t$, $L_z = x\,k_y - y\,k_x$ y la constante de Carter $Q$ se conservan entre el principio y el final de cada rayo ($a = 0.1$ y $0.9$; Float64 con `Vern9` y Float32 con `Tsit5`). |
| `test/gpu/propagate_gpu_tests.jl` | Solo con GPU. `propagate` en la GPU, Float32: sin memoria pedida dentro del kernel (púlsar y disco); $10^4$ y $10^5$ rayos, cada uno a $\leq 3$ ulp de su borde; mismo borde que la CPU en Float64 y diferencia relativa mediana $< 10^{-5}$; disco de acreción con el mismo final que la CPU. |
| `test/gpu/callback_gpu_tests.jl` | Solo con GPU. `boundary_callback(region, backend)` usado directamente con `solve` y `EnsembleGPUKernel`: `DiscreteCallback`, sin memoria dentro del kernel, $10^4$ rayos a $\leq 3$ ulp del borde, mismo borde que `Tsit5` en la CPU salvo unos pocos rayos rasantes ($\leq m/500$: entran a $r < R_\text{in}$ y salen dentro de un mismo paso de la GPU, ver TAREAS). |

Las alocaciones se miden dentro de una función: medidas en el ámbito global (o con un alias global
no constante) dan resultados falsos.

# Prueba en GPU

`Pkg.test()` busca solo la GPU de la computadora y, si encuentra una que funciona, corre en ella los
tests de `test/gpu/`. No hay que elegir la GPU ni instalar nada aparte: los paquetes de las cuatro GPUs
son dependencias de test y `Pkg.test` los instala.

| GPU | Paquete | Archivo de backend | Probada en GPU real |
|---|---|---|---|
| NVIDIA | CUDA.jl | `backend_cuda.jl` | Sí (A30, con los scripts anteriores, antes de `move_to_crossing!`) |
| AMD | AMDGPU.jl | `backend_amdgpu.jl` | No |
| Intel | oneAPI.jl | `backend_oneapi.jl` | Sí (Intel Arc, Windows): todos los tests OK |
| Apple | Metal.jl | `backend_metal.jl` | No |

`test/gpu/gpu_tests.jl` carga los paquetes (Metal.jl solo en macOS; CUDA.jl, AMDGPU.jl y oneAPI.jl en
el resto), toma la primera GPU que funciona en ese orden e incluye su archivo de backend, que define
`gpu_backend()`, `gpu_name()` y `device_llvm(f)` (el código LLVM del kernel). Sin GPU imprime
"No GPU found" y los saltea; el código del kernel de GPU se sigue probando en la CPU
(`EnsembleGPUKernel(CPU())`, en `test/propagate/`). El CI no tiene GPU.

En la GPU todo se corre en Float32 (las de Apple y algunas de Intel no tienen Float64) y se compara con
la CPU en Float64. El chequeo de memoria busca `gpu_malloc` en el código del kernel: si el kernel pide
memoria mientras corre, muchos rayos llenan la memoria de la GPU ("Out of dynamic GPU memory"), y en
GPUs sin memoria dinámica (Intel, Apple) el kernel ni siquiera compila.

# Benchmarks

Los tiempos (`@btime`) no son parte de los tests: están en `benchmark/benchmarks.jl`, con su propio
entorno, y se corren a mano.

```julia
# desde la carpeta del proyecto (la primera vez: instantiate)
julia --project=benchmark -e "using Pkg; Pkg.instantiate()"
julia --project=benchmark benchmark/benchmarks.jl
julia --project=benchmark benchmark/integration_step.jl   # costo de un paso u_n → u_{n+1} + gráfico
```

`benchmark/integration_step.jl` mide con `@benchmark` cuánto cuesta, dado un estado $u_n$, obtener $u_{n+1}$ en CPU (Float64),
y regenera `benchmark/integration_step.png`, el gráfico de la sección "Rendimiento" del
README.

En Julia 1.10, `benchmark/Project.toml` no reconoce la sección `[sources]`: la primera vez hay que
correr `Pkg.develop(path = ".")` con `--project=benchmark` en lugar de `Pkg.instantiate()`.
