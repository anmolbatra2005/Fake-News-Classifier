import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "text": "As Abhishek Banerjee sets off on Bengal yatra, why TMC is betting on it to be a 'game changer' before Assembly polls"
}

response = requests.post(url, json=data)

print("Status Code:", response.status_code)
print("Response:", response.json())
