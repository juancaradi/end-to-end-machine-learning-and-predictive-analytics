## Documentación: Base de Datos de Clasificación (Credit Card Default)

**a) Nombre de la base de datos:** dataset_clasificacion.csv (Originalmente: UCI_Credit_Card.csv)

---

**b) Fuente (URL):** https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset

---

**c) Descripción general del problema:** El incumplimiento de pagos en tarjetas de crédito constituye un problema central en la gestión del riesgo financiero, ya que impacta directamente la estabilidad de las entidades crediticias y las decisiones relacionadas con la concesión de crédito.

El sector financiero enfrenta el reto de identificar qué clientes presentan mayor probabilidad de incumplimiento. Un error en esta clasificación puede generar pérdidas significativas (falsos negativos) o la pérdida de clientes potencialmente rentables (falsos positivos).

Este problema permite modelar el riesgo de incumplimiento de los clientes a partir de variables demográficas, financieras y de comportamiento transaccional reciente (abril a septiembre de 2005).

---

**d) Objetivo del análisis:** Construir un modelo predictivo de clasificación binaria capaz de predecir si un cliente incurrirá en incumplimiento de pago el mes siguiente, estimando su nivel de riesgo a partir de su perfil financiero y su comportamiento de pago en los últimos seis meses.

---

**e) Variable objetivo (variable respuesta):** default.payment.next.month *(Categórica nominal binaria: 1 = incumplimiento (default), 0 = pago a tiempo).*

---

**f) Diccionario de variables:**

* **ID**: Identificador único del cliente. *(No predictiva; debe excluirse del modelo).*

* **LIMIT_BAL**: Límite de crédito otorgado al cliente (en dólares taiwaneses). Incluye crédito individual y suplementario. *(Numérica continua).*

* **SEX**: Género del cliente (1 = hombre; 2 = mujer). *(Categórica nominal).*

* **EDUCATION**: Nivel educativo (1 = posgrado; 2 = universidad; 3 = bachillerato; 4 = otros).  
  *Para el preprocesamiento:* Valores atípicos (0, 5, 6) se agrupan en la categoría "otros". *(Categórica nominal).*

* **MARRIAGE**: Estado civil (1 = casado; 2 = soltero; 3 = otros).  
  *Nota de preprocesamiento:* Valores en 0 se agrupan en la categoría "otros". *(Categórica nominal).*

* **AGE**: Edad del cliente en años. *(Numérica discreta).*

---

**Historial de pago (variables temporales):**
* **PAY_0**: Estado de pago en septiembre de 2005 (mes más reciente).  
* **PAY_2** a **PAY_6**: Estado de pago de agosto a abril de 2005 respectivamente.  
*(Variables numéricas discretas codificadas; valores positivos indican meses de atraso. Valores -2 (sin uso), -1 (pago total) y 0 (pago parcial) indican estados sin mora efectiva).*

**Estados de cuenta (BILL_AMT):**
* **BILL_AMT1** a **BILL_AMT6**: Monto facturado mensualmente de septiembre a abril de 2005.  
*(Numéricas continuas; pueden ser negativas por sobrepagos).*

**Pagos realizados (PAY_AMT):**
* **PAY_AMT1** a **PAY_AMT6**: Monto pagado mensualmente de septiembre a abril de 2005.  
*(Numéricas continuas).*

---

**g) Número de observaciones:** 30,000 registros.

---

**h) Número de variables:** 25 columnas (1 identificador, 23 variables predictoras y 1 variable objetivo).

---

**i) Posibles hipótesis de estudio:**

1. **Poder predictivo del historial reciente:** Se plantea que el estado de pago del mes más reciente (PAY_1) tendrá un peso predictivo significativamente superior al de los meses más antiguos (PAY_6), demostrando que el comportamiento de pago inmediato es el mejor indicador de riesgo futuro.

2. **Relación inversa entre límite y riesgo:** Se hipotetiza que existe una relación entre el límite de crédito (`LIMIT_BAL`) y la probabilidad de default; asumiendo que clientes con límites más altos (previamente filtrados por la entidad) tienden a presentar mayor estabilidad financiera.

3. **Predominancia del comportamiento sobre la demografía:** Se espera que las variables de comportamiento financiero (historial de pagos, niveles de deuda y montos abonados) superen en importancia a las variables demográficas (edad, sexo, educación) para determinar la frontera de decisión entre un cliente solvente y uno en riesgo.

4. **Efecto de la carga financiera relativa:** Se plantea que el riesgo de default no depende solo del monto de la deuda (`BILL_AMT`), sino de su proporción respecto al límite disponible (`LIMIT_BAL`), donde una alta utilización del crédito incrementa la probabilidad de incumplimiento.