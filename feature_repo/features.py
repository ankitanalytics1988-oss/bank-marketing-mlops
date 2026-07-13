from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64

bank_client = Entity(name="bank_client", join_keys=["bank_client_id"], value_type=ValueType.INT64)

bank_marketing_source = FileSource(
    path="data/bank_marketing_features.parquet",
    timestamp_field="event_timestamp",
)

bank_marketing_features = FeatureView(
    name="bank_marketing_features",
    entities=[bank_client],
    ttl=None,
    schema=[
        Field(name="age", dtype=Float32),
        Field(name="duration", dtype=Float32),
        Field(name="campaign", dtype=Float32),
        Field(name="pdays", dtype=Float32),
        Field(name="previous", dtype=Float32),
        Field(name="emp_var_rate", dtype=Float32),
        Field(name="cons_price_idx", dtype=Float32),
        Field(name="cons_conf_idx", dtype=Float32),
        Field(name="euribor3m", dtype=Float32),
        Field(name="nr_employed", dtype=Float32),
        Field(name="duration_log", dtype=Float32),
        Field(name="campaign_high", dtype=Int64),
        Field(name="pdays_flag", dtype=Int64),
    ],
    source=bank_marketing_source,
)
