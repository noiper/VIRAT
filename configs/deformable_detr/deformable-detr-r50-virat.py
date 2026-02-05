_base_ = 'deformable-detr-refine-twostage_r50_16xb2-50e_coco.py'

# Change num_classes to match YOUR VIRAT classes (5 classes)
model = dict(
    bbox_head=dict(num_classes=5))

# Load COCO pretrained weights for transfer learning
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/deformable_detr/deformable-detr-refine-twostage_r50_16xb2-50e_coco/deformable-detr-refine-twostage_r50_16xb2-50e_coco_20221021_184714-acc8a5ff.pth'

# Adjust training epochs (start with fewer for finetuning)
train_cfg = dict(max_epochs=24)

auto_scale_lr = dict(base_batch_size=16)

# Update dataset paths to YOUR VIRAT dataset
data_root = '../dataset/VIRAT/'

# Define your VIRAT classes (exactly as they appear in your annotations)
metainfo = {
    'classes': ('person', 'car', 'vehicles', 'object', 'bike'),
    'palette': [
        (220, 20, 60),   # person - red
        (119, 11, 32),   # car - dark red
        (0, 0, 142),     # vehicles - blue
        (0, 0, 230),     # object - bright blue
        (255, 0, 255)    # bike - magenta
    ]
}

train_dataloader = dict(
    batch_size=2,  # Adjust based on your GPU memory
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='train.json',
        data_prefix=dict(img='train_videos/')))

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='val.json',
        data_prefix=dict(img='val_videos/')))

# No test set, so use val for testing
test_dataloader = val_dataloader

# Validation evaluator
val_evaluator = dict(ann_file=data_root + 'val.json')

# Test evaluator (same as val)
test_evaluator = val_evaluator
