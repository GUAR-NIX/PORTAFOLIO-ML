🇪🇸 **Español** · 🇺🇸 [English](README.md)

# Portafolio de Machine Learning

Clasificación con costo, pronóstico, recomendación, valor de vida del cliente, visión por computadora y detección de fraude, con validación sin fuga, intervalos y APIs.

**Herramientas principales:** scikit-learn · LightGBM · PyTorch · SHAP · FastAPI

Cada carpeta es un proyecto independiente, con su propio README (resultados primero), guía paso a paso, pruebas automáticas y cómo reproducirlo. Los datos crudos no se versionan: cada proyecto trae un script que los descarga desde la fuente oficial.

## Proyectos

| Proyecto | De qué trata |
|---|---|
| [**📞 ¿A quién llamar? Campaña de depósitos a plazo con ML**](bank-marketing-umbral-costo/README.es.md) | Modelo que decide a qué clientes debe llamar un banco para ofrecer un depósito a plazo, con la probabilidad calibrada de que acepten y un umbral elegido por costo/beneficio de cada llamada. Datos reales de telemercadeo de un… |
| [**💎 ¿Quién sigue vivo y cuánto vale? CLV y retención en retail (BG/NBD + Gamma-Gamma)**](clv-retail-bgnbd/README.es.md) | Sistema probabilístico que estima qué clientes siguen activos, cuántas veces comprarán, cuál será su ticket medio y a quién conviene rescatar en un comercio minorista donde el abandono ocurre en silencio. Evaluado sobre UCI… |
| [**🚲 ¿Cuántas bicis saldrán de cada estación mañana? Pronóstico de demanda por estación y hora (Citi Bike + clima)**](demanda-citibike-pronostico/README.es.md) | Citi Bike mueve decenas de miles de bicicletas al día y cada noche hay que rebalancear: llevar bicis a las estaciones que se vaciarán en las horas pico de mañana. Para decidirlo hace falta saber, la noche anterior, cuántas… |
| [**💳 Detección de fraude con tarjetas: anomalías no supervisadas frente a modelos supervisados**](deteccion-fraude-tarjetas/README.es.md) | Datos: 284.807 transacciones reales de titulares europeos (ULB / Worldline, dos días de septiembre de 2013), con 492 fraudes (0,17 %). |
| [**🛰️ Uso de suelo con Sentinel-2 (EuroSAT): índices espectrales vs. Transfer Learning en CPU**](eurosat-uso-de-suelo/README.es.md) | Datos: 27.000 escenas de EuroSAT RGB en sus particiones oficiales: 16.200 de entrenamiento · 5.400 de validación · 5.400 de prueba. |
| [**🎬 ¿Qué película ver ahora? Recomendador sobre MovieLens 25M**](recomendador-movielens/README.es.md) | Sistema de recomendación de películas entrenado con 25 millones de calificaciones de 162 mil usuarios (MovieLens 25M, 1995 → 2019). Combina filtrado colaborativo implícito (ALS), un modelo de contenido con géneros y el Tag Genome… |

## Cómo usar este repositorio

```bash
git clone https://github.com/GUAR-NIX/portafolio-ml.git
cd portafolio-ml
python scripts/artifacts.py fetch --project <proyecto>   # modelos entrenados y tablas procesadas, con SHA-256 verificado
cd <proyecto>
```

Los modelos entrenados y las tablas procesadas no se guardan en Git: son adjuntos del [Release `artifacts-v1`](https://github.com/GUAR-NIX/PORTAFOLIO-ML/releases/tag/artifacts-v1), listados con su tamaño y SHA-256 en [`artifacts.json`](artifacts.json).

Dentro de cada proyecto, sigue la sección «Cómo reproducir» de su README y `docs/GUIA_PASO_A_PASO.md`.

## Historial del repositorio

Estos proyectos se construyeron antes de crear este repositorio y se publicaron juntos en un primer commit el
8 de noviembre de 2026, así que el historial empieza ahí y no muestra el trabajo paso a paso. La guía paso a paso de
cada proyecto (`docs/GUIA_PASO_A_PASO.md`) explica cada paso e incluye preguntas de entrevista con su respuesta. Los
cambios posteriores tienen sus propios commits.

## Autor

**Erick Guarnizo** · [LinkedIn](https://www.linkedin.com/in/erick-g-571a7b3b4)

## Licencia

El código está bajo licencia [MIT](LICENSE). Los datos de cada proyecto conservan la licencia de su fuente, indicada en su README.
