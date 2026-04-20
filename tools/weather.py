import json
import requests
from geopy.geocoders import Nominatim

def get_coordinates(location: str) -> tuple[float, float]:
    geolocator = Nominatim(user_agent="weather_tool")
    result = geolocator.geocode(location)
    if result is None:
        raise ValueError(f"Could not find location: {location}")
    return result.latitude, result.longitude


def get_weather(location: str, units: str = "celsius") -> dict:
    print(f"\n  [Tool executing] get_weather(location='{location}', units='{units}')")
    lat, lng = get_coordinates(location)

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lng,
        "current_weather": True,
        "hourly": "precipitation_probability,relative_humidity_2m",
        "forecast_days": 1,
        "temperature_unit": "fahrenheit" if units == "fahrenheit" else "celsius"
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    weather = data["current_weather"]

    weather_codes = {
        0: "clear sky", 1: "mainly clear", 2: "partly cloudy",
        3: "overcast", 45: "foggy", 48: "foggy", 51: "light drizzle",
        61: "light rain", 63: "moderate rain", 65: "heavy rain",
        80: "rain showers", 95: "thunderstorm"
    }

    description = weather_codes.get(weather["weathercode"], "mixed conditions")
    precip_prob = data["hourly"]["precipitation_probability"][0]
    humidity = data["hourly"]["relative_humidity_2m"][0]

    result = {
        "location": location,
        "temperature": weather["temperature"],
        "units": units,
        "conditions": description,
        "wind_speed_kmh": weather["windspeed"],
        "precipitation_probability_percent": precip_prob,
        "humidity_percent": humidity,
        "is_day": bool(weather["is_day"])
    }

    print(f"  [Tool result] {json.dumps(result, indent=2)}")
    return result


def get_forecast(location: str, days: int = 3) -> dict:
    print(f"\n  [Tool executing] get_forecast(location='{location}', days={days})")
    lat, lng = get_coordinates(location)

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lng,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weathercode",
        "forecast_days": min(days, 7),
        "timezone": "auto"
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    weather_codes = {
        0: "clear sky", 1: "mainly clear", 2: "partly cloudy",
        3: "overcast", 45: "foggy", 51: "light drizzle",
        61: "light rain", 63: "moderate rain", 65: "heavy rain",
        80: "rain showers", 95: "thunderstorm"
    }

    daily = data["daily"]
    forecast = []
    for i in range(len(daily["time"])):
        forecast.append({
            "date": daily["time"][i],
            "max_temp_celsius": daily["temperature_2m_max"][i],
            "min_temp_celsius": daily["temperature_2m_min"][i],
            "conditions": weather_codes.get(daily["weathercode"][i], "mixed"),
            "rain_probability_percent": daily["precipitation_probability_max"][i]
        })

    result = {"location": location, "forecast": forecast}
    print(f"  [Tool result] {len(forecast)} days of forecast data")
    return result


# ── Tool definitions ─────────────────────────────────────

WEATHER_TOOL = {
    "name": "get_weather",
    "description": (
        "Get the current weather conditions for any location. "
        "Use this when the user asks about weather, temperature, "
        "rain, conditions, or what to wear for a specific place. "
        "Always use this tool for weather questions — do not guess "
        "or use training data for current conditions."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": (
                    "The city or location to get weather for. "
                    "Use the most common English name. "
                    "Examples: 'Barcelona', 'New York', 'Tokyo'"
                )
            },
            "units": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature units. Default to celsius unless user specifies fahrenheit."
            }
        },
        "required": ["location"]
    }
}

FORECAST_TOOL = {
    "name": "get_forecast",
    "description": (
        "Get a multi-day weather forecast for a location. "
        "Use this when the user asks about weather over multiple days, "
        "this week, tomorrow, the weekend, or planning ahead. "
        "Use get_weather instead for current conditions right now."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city or location name."
            },
            "days": {
                "type": "integer",
                "description": "Number of days to forecast. Between 1 and 7.",
                "minimum": 1,
                "maximum": 7
            }
        },
        "required": ["location"]
    }
}
