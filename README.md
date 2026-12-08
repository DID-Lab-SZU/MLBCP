# MLBCP

Implementation of **MLBCP: Multi-Layer Bias Cascade Purification for Popularity Bias Mitigation in Large-Scale Recommendations** (WSDM 2027).

## Requirements

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

## Data Preprocessing

Please download the original [data](https://github.com/reczoo):

```bash
python datatransform/datatransform.py
```

## Usage

Examples of running MLBCP from the repository root:

```bash
python main.py -dataset frappe -model wukong -cuda 0
```

## Citation

@inproceedings{wu2027mlbcp,


  author    = {Wu, Yuhao and Tang, Xing and Liu, Dugang and Zhao, Xiangyu and He, Xiuqiang and Ming, Zhong},


  title     = {{MLBCP}: Multi-Layer Bias Cascade Purification for Popularity Bias Mitigation in Large-Scale Recommendations},


  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},


  series    = {WSDM '27},


  year      = {2027},


  location  = {Hong Kong, China}


}
