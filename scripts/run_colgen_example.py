"""Work the three-customer example of README.md through and store every round in results/colgen_example.json."""
from common import RESULTS, write_json

from vrptw.example import DISTANCE, rounds

if __name__ == "__main__":
    write_json(RESULTS / "colgen_example.json", {
        "distance": DISTANCE.tolist(), "one_vehicle_or_more": rounds(low=1), "two_vehicles_or_more": rounds(low=2)})
    print("wrote results/colgen_example.json")
