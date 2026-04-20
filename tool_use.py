import json
import requests
from geopy.geocoders import Nominatim
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# ── Real functions your code executes ───────────────────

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


# ── Tool execution dispatcher ────────────────────────────

def execute_tool(tool_name: str, tool_input: dict) -> str:
    if tool_name == "get_weather":
        result = get_weather(
            location=tool_input["location"],
            units=tool_input.get("units", "celsius")
        )
        return json.dumps(result)

    elif tool_name == "get_forecast":
        result = get_forecast(
            location=tool_input["location"],
            days=tool_input.get("days", 3)
        )
        return json.dumps(result)

    else:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})


# ── Single turn with optional tool use ──────────────────

def chat_with_tools(user_message: str) -> str:
    print(f"\nUser: {user_message}")
    print("-" * 50)

    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1000,
        system=(
            "You are a helpful assistant with access to real-time weather data. "
            "Always use the get_weather tool for current conditions and "
            "get_forecast for future weather questions. "
            "Never use training data for current conditions."
        ),
        tools=[WEATHER_TOOL, FORECAST_TOOL],
        messages=[{"role": "user", "content": user_message}]
    )

    print(f"\n  [Model stop reason]: {response.stop_reason}")

    if response.stop_reason == "tool_use":

        # Collect ALL tool calls — not just the first one
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  [Model requesting tool]: {block.name}")
                print(f"  [Tool input]: {json.dumps(block.input, indent=2)}")

                result = execute_tool(block.name, block.input)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        # Send ALL tool results back in one message
        final_response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1000,
            system=(
                "You are a helpful assistant with access to real-time weather data. "
                "Always use the get_weather tool for current conditions and "
                "get_forecast for future weather questions. "
                "Never use training data for current conditions."
            ),
            tools=[WEATHER_TOOL, FORECAST_TOOL],
            messages=[
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": response.content},
                {
                    "role": "user",
                    "content": tool_results
                }
            ]
        )

        final_text = final_response.content[0].text
        print(f"\nAssistant: {final_text}")
        return final_text

    else:
        direct_text = response.content[0].text
        print(f"\nAssistant: {direct_text}")
        return direct_text


# ── Multi-turn conversation ──────────────────────────────

def run_conversation():
    conversation_history = []

    system_prompt = (
        "You are a helpful weather assistant with access to real-time data. "
        "Use the get_weather tool for current conditions. "
        "Use the get_forecast tool for future weather and planning questions. "
        "After getting weather data, give practical advice — "
        "what to wear, whether to bring an umbrella, good times to go outside."
    )

    print("\n" + "=" * 60)
    print("Weather Assistant — type 'quit' to exit")
    print("=" * 60)

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Ending conversation.")
            break

        if not user_input:
            continue

        conversation_history.append({
            "role": "user",
            "content": user_input
        })

        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1000,
            system=system_prompt,
            tools=[WEATHER_TOOL, FORECAST_TOOL],
            messages=conversation_history
        )

        while response.stop_reason == "tool_use":
            conversation_history.append({
                "role": "assistant",
                "content": response.content
            })

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"\n  [Calling tool: {block.name}({json.dumps(block.input)})]")
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })

            conversation_history.append({
                "role": "user",
                "content": tool_results
            })

            response = client.messages.create(
                model="claude-opus-4-6",
                max_tokens=1000,
                system=system_prompt,
                tools=[WEATHER_TOOL, FORECAST_TOOL],
                messages=conversation_history
            )

        final_text = ""
        for block in response.content:
            if hasattr(block, "text"):
                final_text += block.text

        conversation_history.append({
            "role": "assistant",
            "content": response.content
        })

        print(f"\nAssistant: {final_text}")


# ── Test functions ───────────────────────────────────────

def test_single_turn():
    print("\n" + "=" * 60)
    print("SINGLE TURN TOOL USE TESTS")
    print("=" * 60)

    chat_with_tools("What's the weather like in Barcelona right now?")
    chat_with_tools("How hot is it in Tokyo? Give me fahrenheit.")
    chat_with_tools("What's the capital of France?")
    chat_with_tools("Should I bring an umbrella if I'm going to London today?")


def test_tool_selection():
    print("\n" + "=" * 60)
    print("TOOL SELECTION TESTS")
    print("=" * 60)

    chat_with_tools("What's the weather in Madrid right now?")
    chat_with_tools("What will the weather be like in Paris this week?")
    chat_with_tools("Will it rain in London tomorrow?")
    chat_with_tools("What's the weather in Berlin now, and what will it be like over the next 3 days?")


# ── Entry point ──────────────────────────────────────────

if __name__ == "__main__":
    print("Testing raw weather function...")
    result = get_weather("Barcelona")
    print(f"Raw result: {result}\n")

    test_single_turn()
    test_tool_selection()
    run_conversation()