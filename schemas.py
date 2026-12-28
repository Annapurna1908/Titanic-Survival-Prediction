from pydantic import BaseModel, Field
from typing import Literal


class PassengerInput(BaseModel):

    Pclass: Literal[1, 2, 3]

    Age: float = Field(ge=0, le=100)

    SibSp: int = Field(ge=0, le=10)

    Parch: int = Field(ge=0, le=10)

    Fare: float = Field(ge=0)

    Sex: Literal["Male", "Female"]

    Embarked: Literal["C", "Q", "S"]