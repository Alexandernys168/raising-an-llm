### Symmetry of weights
If you want to list the symmetry of weights in the trained model, save the model to huggingface format as displayed above, then run the following script:

Note: You also must be in the nanotron uv venv with its dependencies.

```
./src/training/see_symmetry.sh <hf model path>
```

Measurements are both printed and graphs are saved to the root directory under the name "symImg.png".
