from model1 import get_model
from dataloader import CompanyModelData


cd = CompanyModelData(company_name="Test", name="test", model_func=get_model, predict_value="Close", lookback=60)
cd.train()
print(cd.evaluate())
print(cd.predict())