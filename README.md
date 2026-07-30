# Motor de Matching Semántico entre Glosario de Negocio y Catálogo Físico

**Sistema de mapeo automático entre definiciones de negocio (Critical Data Elements) y campos físicos de un data warehouse, usando embeddings multilingües y similitud coseno sobre AWS.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-232F3E?style=flat&logo=amazon-aws&logoColor=white)
![Bedrock](https://img.shields.io/badge/Amazon%20Bedrock-FF9900?style=flat)
![S3](https://img.shields.io/badge/S3-569A31?style=flat&logo=amazons3&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)

---

## El problema

En cualquier organización con un data warehouse maduro existen dos vocabularios que no se hablan entre sí:

- **El de negocio.** Un glosario corporativo donde los conceptos se llaman *"número de negocio"*, *"saldo del cliente"*, *"fecha de cierre de cuenta"*. Lo mantiene el área de gobierno de datos y está en lenguaje natural, normalmente en español.
- **El técnico.** Miles de campos físicos distribuidos en cientos de tablas, con nombres como `NUM_BUSINESS`, `UNIT_BUSINESS`, `IMP_SDO_CTA`, `FEC_CIERRE`. Abreviados, en inglés o en spanglish, sin descripción consistente.

Cuando un analista de negocio necesita un dato, la pregunta es siempre la misma: **"¿en qué tabla está esto y cómo se llama ahí?"**. La respuesta tradicional es preguntarle a alguien que lleve años en el área, o revisar documentación desactualizada. Es un cuello de botella que escala mal y que bloquea iniciativas de linaje, calidad y cumplimiento regulatorio.

El matching manual de un catálogo completo es un trabajo de meses. Este motor lo reduce a una lista priorizada de candidatos que un data steward valida.

### Por qué no basta con buscar por texto

Un `LIKE '%negocio%'` no encuentra `NUM_BUSINESS`. Un match exacto no sabe que *"saldo"* e `IMP_SDO` son lo mismo. El problema es **semántico y translingüe**: hay que reconocer equivalencia de significado entre dos idiomas y dos convenciones de nomenclatura distintas.

Ahí es donde los embeddings resuelven lo que la búsqueda léxica no puede.

---

## Arquitectura

```mermaid
flowchart TB
    subgraph IN["Fuentes"]
        A["Glosario de negocio<br/>CDEs · definiciones · sinónimos<br/>área temática · clase"]
        B["Catálogo físico<br/>campo · tabla · schema<br/>dominio · descripción"]
    end

    A --> S3["Amazon S3<br/>zona de ingesta"]
    B --> S3

    S3 --> PREP["Normalización<br/>limpieza de espacios · filtro es_cde<br/>construcción del texto enriquecido"]

    PREP --> T1["Texto CDE<br/>nombre + sinónimos + traducción<br/>+ descripción + área + clase"]
    PREP --> T2["Texto campo<br/>campo + tabla + schema<br/>+ dominio + descripción"]

    T1 --> CACHE{"¿Embedding<br/>en caché?"}
    T2 --> CACHE

    CACHE -->|"sí"| VEC["Vectores recuperados"]
    CACHE -->|"no"| BR["Amazon Bedrock<br/>Cohere Embed Multilingual v3<br/>normalización L2"]
    BR --> STORE["Persistencia de embeddings"]
    STORE --> VEC

    VEC --> SIM["Similitud coseno<br/>matriz CDEs × campos"]

    SIM --> TOP["Top-N candidatos por CDE"]
    TOP --> CLS{"score ≥ umbral<br/>y rank = 1"}
    CLS -->|"sí"| AUTO["AUTO_MATCH<br/>propuesto para aprobación"]
    CLS -->|"no"| REV["REVIEW<br/>cola de validación humana"]

    AUTO --> OUT["Resultados a S3"]
    REV --> OUT

    VEC --> Q["Búsqueda por concepto<br/>consulta en lenguaje natural<br/>→ campos físicos candidatos"]

    style BR fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    style SIM fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style AUTO fill:#e3f2fd,stroke:#1565c0
    style REV fill:#fce4ec,stroke:#c2185b
```

---

## Cómo funciona

### 1. Construcción del texto enriquecido

Un nombre de campo aislado tiene muy poca señal: `NUM_BUS` no dice nada por sí solo. Antes de vectorizar, cada entidad se expande concatenando todo su contexto disponible:

| Lado | Composición del texto |
|---|---|
| **Campo físico** | `campo` + `tabla` + `schema` + `dominio` + `descripción` |
| **CDE** | `nombre` + `sinónimos` + `nombre en español` + `descripción` + `área temática` + `clase` |

Los sinónimos del glosario son especialmente valiosos: son el puente explícito entre cómo nombra el concepto el negocio y cómo lo nombra la operación.

### 2. Embeddings multilingües

Se usa **Cohere Embed Multilingual v3** vía Amazon Bedrock. La elección del modelo es la decisión técnica más importante del proyecto: el corpus mezcla español (glosario de negocio) con inglés y abreviaturas técnicas (catálogo físico). Un modelo monolingüe proyecta ambos idiomas a regiones distintas del espacio vectorial y el matching se degrada. Cohere multilingual está entrenado explícitamente para alinear ambos.

Los vectores se **normalizan a norma L2**, lo que hace que la similitud coseno sea equivalente al producto punto y acota todos los scores al rango [-1, 1] de forma comparable.

### 3. Similitud coseno y ranking

Se calcula la matriz completa de similitud entre los *n* CDEs y los *m* campos físicos. Para cada CDE se extraen los **top-5 candidatos** ordenados por score.

La intuición geométrica: cada texto es un punto en un espacio de cientos de dimensiones donde la dirección codifica significado. El coseno mide el ángulo entre dos vectores, ignorando su magnitud — dos textos que hablan de lo mismo apuntan hacia el mismo lado aunque uno sea mucho más largo que el otro.

### 4. Clasificación de resultados

| Estado | Criterio | Acción |
|---|---|---|
| `AUTO_MATCH` | rank 1 **y** score ≥ umbral | Propuesta directa, sujeta a aprobación |
| `REVIEW` | resto de candidatos | Cola de validación por data steward |

El diseño es deliberadamente **human-in-the-loop**. El motor no decide: prioriza. Reduce el espacio de búsqueda de miles de campos a cinco candidatos ordenados, que es donde está el ahorro real de tiempo.

### 5. Caché de embeddings

Las llamadas a Bedrock cuestan dinero y tiempo. El sistema cachea los vectores generados para no recalcularlos entre ejecuciones, lo que hace viable iterar sobre el pipeline sin repetir el gasto de inferencia en cada corrida.

---

## Búsqueda semántica por concepto

Además del matching masivo, el motor expone una función de consulta libre pensada para usuarios de negocio:

```python
matcher.buscar_por_concepto("saldo del cliente", top_n=10)
```

Devuelve los campos físicos más cercanos al concepto, con su tabla, schema, score y una etiqueta de relevancia (Alta / Media / Baja). Es la interfaz que convierte el modelo en una herramienta de autoservicio: el analista escribe en su idioma y obtiene coordenadas técnicas.

---

## Componentes AWS

| Servicio | Rol |
|---|---|
| **Amazon Bedrock** | Generación de embeddings (Cohere Embed Multilingual v3) |
| **Amazon S3** | Ingesta de catálogos y persistencia de resultados |
| **DynamoDB** | Caché de embeddings por elemento (con TTL) |
| **OpenSearch** | Búsqueda vectorial para escalar más allá de la matriz en memoria |

---

## Estado y roadmap

El motor está funcional end-to-end. Las siguientes líneas de trabajo son las que lo llevan de prototipo a sistema productivo:

- [ ] **Marco de evaluación.** Es la prioridad. Construir un *gold standard* etiquetado manualmente (~100 CDEs) y medir **precision@1** y **recall@5**. El umbral de auto-match debe derivarse de la distribución de scores de pares correctos vs. incorrectos, no fijarse a priori.
- [ ] **Batching de llamadas a Bedrock.** Cohere acepta hasta 96 textos por invocación; procesar por lotes reduce las llamadas en dos órdenes de magnitud.
- [ ] **Caché granular por elemento en DynamoDB.** El caché actual invalida el corpus completo ante cualquier cambio. Cachear por hash de texto individual permite embeber solo los elementos nuevos mediante `batch_get_item`.
- [ ] **Diferenciar `input_type` en las consultas.** Cohere entrena `search_query` y `search_document` por separado para búsqueda asimétrica; usar el tipo correcto en cada lado mejora el ranking.
- [ ] **Diccionario de expansión de abreviaturas.** Preprocesar `NUM→número`, `CTA→cuenta`, `SDO→saldo`, `IMP→importe`, `FEC→fecha` antes de vectorizar. Es la mejora de mayor impacto por unidad de esfuerzo: los tokenizadores manejan mal las abreviaturas corporativas.
- [ ] **Búsqueda híbrida.** Combinar recuperación densa (embeddings) con léxica (BM25) y fusionar rankings con *reciprocal rank fusion*. Lo denso captura equivalencia semántica; lo léxico captura coincidencias literales de token. La combinación supera a ambos por separado.
- [ ] **Migración a OpenSearch** para catálogos grandes, evitando materializar la matriz completa de similitud en memoria.
- [ ] **Bucle de retroalimentación.** Registrar las validaciones y rechazos de los data stewards para reentrenar umbrales y, eventualmente, un reranker supervisado.

---

## Estructura

```
.
├── README.md
├── src/
│   └── cde_matcher.py           # Motor de matching
├── config/
│   └── settings.example.yaml    # Plantilla de configuración
├── data/
│   └── sample/                  # Catálogos de ejemplo sintéticos
└── notebooks/
    └── exploracion.ipynb
```

---

## Uso

```python
matcher = CDEMatcher(
    s3_bucket="<bucket>",
    dynamodb_table="<tabla-cache>",
    region="us-east-1"
)

matcher.cargar_datos_s3("catalogo/campos_fisicos.csv", "catalogo/glosario_negocio.csv")
matcher.generar_embeddings()

resultados = matcher.match_cde_a_campos(threshold_auto=0.75, top_n=5)
matcher.guardar_resultados_s3(resultados, "resultados/matching.csv")
```

---

## Stack

`Python` · `boto3` · `Amazon Bedrock` · `Amazon S3` · `DynamoDB` · `OpenSearch` · `NumPy` · `pandas` · `scikit-learn`

## Conceptos aplicados

Embeddings multilingües · Recuperación semántica densa · Similitud coseno y normalización L2 · Caché de inferencia · Arquitectura human-in-the-loop · Gobierno y linaje de datos · Diseño de servicios sobre AWS

---

## Autor

**Alfredo** — Data Engineer / Data Scientist
