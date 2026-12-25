# Setup Instructions for Model

1. **Select a model and navigate to its directory**:
   ```bash
   cd path/to/model_directory
   ```

2. **Install model dependencies** from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set the environment variable** `MODEL_WEIGHTS_PATH` to specify the full path to the pre-trained weights file:
   ```bash
   export MODEL_WEIGHTS_PATH=/path/to/model_weights.pth
   ```

   If this variable is unset, empty, or points to a missing file, ResNet18 uses
   an ImageNet-pretrained backbone and a randomly initialized classification
   head. 
