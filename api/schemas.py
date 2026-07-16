"""Pydantic schemas for the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


Job = Literal[
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
]
Marital = Literal["divorced", "married", "single", "unknown"]
Education = Literal[
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "illiterate",
    "professional.course",
    "university.degree",
    "unknown",
]
YesNoUnknown = Literal["no", "yes", "unknown"]
Contact = Literal["cellular", "telephone", "unknown"]
Month = Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DayOfWeek = Literal["mon", "tue", "wed", "thu", "fri"]
PreviousOutcome = Literal["failure", "nonexistent", "success", "unknown"]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    age: int = Field(..., ge=18, le=100)
    job: Job
    marital: Marital
    education: Education
    default: YesNoUnknown
    housing: YesNoUnknown
    loan: YesNoUnknown
    contact: Contact
    month: Month
    day_of_week: DayOfWeek
    duration: int = Field(..., ge=0)
    campaign: int = Field(..., ge=1, le=50)
    pdays: int = Field(..., ge=0)
    previous: int = Field(..., ge=0)
    poutcome: PreviousOutcome
    emp_var_rate: float = Field(..., alias="emp.var.rate")
    cons_price_idx: float = Field(..., alias="cons.price.idx")
    cons_conf_idx: float = Field(..., alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(..., alias="nr.employed")

    def to_model_row(self) -> dict[str, object]:
        """Return one raw bank-additional row using the original dataset column names."""
        return self.model_dump(by_alias=True)


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 = not likely to accept, 1 = likely to accept")
    probability: float = Field(..., description="Estimated probability for target class 1: likely to accept")
