
import json

path = "RUOD/RUOD_ANN/instances_train.json"

with open(path, "r") as file:
    data = json.load(file)

print("FIRST IMAGE:")
print(data["images"][0])

print("\nFIRST ANNOTATION:")
print(data["annotations"][0])

print("\nFIRST CATEGORY:")
print(data["categories"][0])