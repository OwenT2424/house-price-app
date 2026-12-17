from pydantic import BaseModel, Field


class HousingFeatures(BaseModel):
    MedInc: float = Field(..., gt=0, description="Median income in block group (in $10k)")
    HouseAge: float = Field(..., ge=0, description="Median house age in block group")
    AveRooms: float = Field(..., gt=0, description="Average number of rooms per household")
    AveBedrms: float = Field(..., gt=0, description="Average number of bedrooms per household")
    Population: float = Field(..., gt=0, description="Block group population")
    AveOccup: float = Field(..., gt=0, description="Average number of household members")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="Block group latitude")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="Block group longitude")

    model_config = {
        "json_schema_extra": {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_value_100k: float
    predicted_price_usd: float