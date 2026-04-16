# 2-Channel Adaptation

Changes made to support 2-channel input instead of RGB (3-channel).

## `models/edsr.py`

In both `make_edsr_baseline` and `make_edsr`:

```python
args.n_colors = 2  # was 3
```

## `models/sronet.py`

Output layer changed to 2 channels:

```python
self.fc2 = nn.Conv2d(256, 2, 1)  # was 3
```