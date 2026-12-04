# Banco de Pruebas Modular CNN para CIFAR-10 (PyTorch)

Laboratorio de experimentación modular en **PyTorch** diseñado para entrenar y comparar redes neuronales convolucionales (`ModularVGG`) sobre el dataset **CIFAR-10** (imágenes RGB de $32 \times 32$) en una GPU local (optimizado para 6GB de VRAM).

Permite intercambiar con una sola línea en [`config.py`](config.py):
- **Funciones de activación (`ACTIVATION_FACTORY`):** `"relu"`, `"gelu"`, `"mish"`, `"silu"`, `"leaky_relu"`, `"elu"`
- **Optimizadores (`OPTIMIZER_FACTORY`):** `"adam"`, `"adamw"`, `"sgd"`, `"rmsprop"`
- **Planificadores de Learning Rate (`SCHEDULER_FACTORY`):** `"none"`, `"cosine"` (`CosineAnnealingLR`), `"step"` (`StepLR`), `"plateau"` (`ReduceLROnPlateau`)
- **Regularización:** `BatchNorm2d`, `Dropout2d` / `Dropout`, `weight_decay`
- **Modos de aumento de datos (`aug_mode` con `torchvision.transforms.v2`):** `"none"`, `"standard"`, `"strong"`

---

## Estructura del Proyecto

```text
CIFAR-10/
├── config.py                                  # Panel de control: configuración global y cola EXPERIMENTS
├── main.py                                    # Orquestador: ejecuta la cola, limpia VRAM y exporta CSVs
├── requirements.txt                           # Dependencias del proyecto
├── pytest.ini                                 # Configuración de pruebas automatizadas
├── Guia_Arquitectura_y_Proyecto_CIFAR10.pdf   # Manual técnico detallado en PDF
├── src/
│   ├── __init__.py
│   ├── dataset.py                             # Descarga CIFAR-10 y pipelines transforms.v2
│   ├── models.py                              # ACTIVATION_FACTORY, ConvBlock y ModularVGG
│   ├── trainer.py                             # OPTIMIZER_FACTORY, SCHEDULER_FACTORY y bucles train/eval
│   └── utils.py                               # Semillas, limpieza de VRAM y persistencia en CSV
└── tests/                                     # 30 pruebas unitarias e integrales con pytest
```

---

## Instalación y Uso Rápido

1. **Crear entorno virtual e instalar dependencias:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```

2. **Ejecutar la suite de tests automatizados:**
   ```powershell
   .\.venv\Scripts\python -m pytest -v
   ```

3. **Ejecutar la cola de experimentos sobre CIFAR-10:**
   Editá la lista `EXPERIMENTS` en `config.py` y ejecutá:
   ```powershell
   .\.venv\Scripts\python main.py
   ```
   Los resultados se guardarán automáticamente en `runs/YYYY-MM-DD_HH-MM-SS/`:
   - `summary_results.csv`: Tabla comparativa final de todos los experimentos.
   - `epoch_history.csv`: Evolución época por época (incluyendo `lr`, `train_loss`, `train_acc`, `val_loss`, `val_acc`).
   - `checkpoints/best_<experimento>.pt`: Pesos del mejor modelo de cada corrida.
