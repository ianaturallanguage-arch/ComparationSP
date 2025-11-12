# Fixing Jupyter Notebook Import Errors

If you're getting `TypeError: create_progen_dataloaders() got an unexpected keyword argument`, this is likely due to cached imports in Jupyter.

## Quick Fix

**Option 1: Restart Kernel (Recommended)**
1. In Jupyter: `Kernel` → `Restart Kernel`
2. Re-run all cells

**Option 2: Manual Reload**
Add this at the top of your notebook cell:

```python
import importlib
import progen_data_loader
importlib.reload(progen_data_loader)
from progen_data_loader import create_progen_dataloaders, load_dataset, ProGenDataset
```

**Option 3: Use Direct Import**
If the above doesn't work, you can call the function with explicit parameters:

```python
# Instead of:
train_loader, val_loader = create_progen_dataloaders(
    data_dir, 
    batch_size=batch_size,
    tokenizer=tokenizer,
    use_progen_format=use_progen_format,
    family_token=family_token
)

# Try calling load_dataset separately first:
from progen_data_loader import load_dataset, ProGenDataset
from torch.utils.data import DataLoader

train_sequences, val_sequences = load_dataset(
    data_dir, 
    use_progen_format=use_progen_format,
    family_token=family_token
)

train_dataset = ProGenDataset(train_sequences, tokenizer=tokenizer, max_len=300)
val_dataset = ProGenDataset(val_sequences, tokenizer=tokenizer, max_len=300)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
```

## Verify Function Signature

To check if the function has the correct signature, run:

```python
import inspect
from progen_data_loader import create_progen_dataloaders
print(inspect.signature(create_progen_dataloaders))
```

You should see:
```
(data_dir='/kaggle/input/serine-proteases', batch_size=8, tokenizer=None, use_progen_format=True, family_token=None)
```

If you see a different signature, the module needs to be reloaded.

