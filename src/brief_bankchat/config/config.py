from pathlib import Path
import yaml


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding='utf-8') as f:
        return yaml.safe_load(f)

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / 'configs'
DATASET_CFG = load_yaml('dataset_config.yaml')
QLORA_CFG = load_yaml('qlora_config.yaml')

# dataset
DATASET = DATASET_CFG['dataset']
SEED = DATASET_CFG['seed']
SPLIT = DATASET_CFG['split']
SYSTEM_PROMPT = DATASET_CFG['system_prompt']
RAW_DATA_PATH = ROOT / DATASET_CFG['paths']['raw']
PROCESSED_DATA_PATH = ROOT / DATASET_CFG['paths']['processed']

# model / training
MODEL = QLORA_CFG['model']['name']
NAME = QLORA_CFG['model']['short_name']
QUANT = QLORA_CFG['quantization']
GEN = QLORA_CFG['generation']
LORA = QLORA_CFG['lora']
TRAIN = QLORA_CFG['training']
EVAL_QUESTIONS = QLORA_CFG['eval_questions']
# outputs
OUTPUTS_DIR = ROOT / QLORA_CFG['paths']['outputs']
ADAPTERS_DIR = ROOT / QLORA_CFG['paths']['adapters']
CHECKPOINTS_DIR = ROOT / QLORA_CFG['paths']['checkpoints']
ANSWERS_DIR = ROOT / QLORA_CFG['paths']['answers']
