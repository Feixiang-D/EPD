# EPD
A pytorch implementation for the paper: "EPD: A Spatial-Temporal Decoupling Method Via Explicit Period Modeling For Traffic Flow Prediction".

## Getting Started

### Environment Requirements

The code is built based on Python 3.12.7, PyTorch 2.5.1, and [EasyTorch](https://github.com/cnstark/easytorch).

We implement our code based on [BasicTS](https://github.com/zezhishao/BasicTS/tree/master).

Dependency can be installed using the following command:

```bash
pip install -r requirements.txt
```

### Download Data
You can download data from [BasicTS](https://github.com/GestaltCogTeam/BasicTS/blob/master/docs/dataset_design.md) and unzip it
into the `datasets` directory.

We use four datasets: `PEMS03`, `PEMS04`, `PEMS07`, and `PEMS08`.  
Each dataset directory should contain the following three files:

dataset:[Google Drive](https://drive.google.com/drive/folders/14EJVODCU48fGK0FkyeVom_9lETh80Yjp?usp=sharing) or [百度网盘](https://pan.baidu.com/s/1shA2scuMdZHlx6pj35Dl7A?pwd=s2xe) 下载 `all_data.zip` 文件。下载后，找到pems系列数据集。将文件解压至 `datasets/` 目录：
### Statistical Prior Initialization
Run `Initialization.py` to generate the initialization matrices for learnable daily and weekly embeddings. The results 
will be automatically saved in the `datasets/{dataset_name}` directory.

For example:
```bash
python Initialization.py -d PEMS08
```

Two `.npy` files will be generated:
- `daily_init.npy`
- `weekly_init.npy`

These files will be automatically loaded during model training.

## Run
To train the model, run:

```bash
python train.py --cfg='baselines/EPD/PEMS03.py'
python train.py --cfg='baselines/EPD/PEMS04.py'
python train.py --cfg='baselines/EPD/PEMS07.py'
python train.py --cfg='baselines/EPD/PEMS08.py'
```
