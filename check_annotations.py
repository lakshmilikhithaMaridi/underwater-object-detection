
import json

path = "RUOD/RUOD_ANN/instances_train.json"

with open(path, "r") as file:
    data = json.load(file)

print("Total images:", len(data["images"]))
print("Total annotations:", len(data["annotations"]))

print("\nObject categories:")

for category in data["categories"]:
    print(
        "ID:", category["id"],
        "| Name:", category["name"]
    )
