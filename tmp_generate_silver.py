from pathlib import Path
import pandas as pd
from bank_marketing.data.preprocess import preprocess_bank_marketing_data

bronze_path = Path('data/bronze/bank-additional.csv')
silver_path = Path('data/silver/bank_additional_processed.csv')
df = pd.read_csv(bronze_path)
processed = preprocess_bank_marketing_data(df, output_path=silver_path)
print('saved', silver_path, processed.shape)
print(processed.head(2).to_string())
