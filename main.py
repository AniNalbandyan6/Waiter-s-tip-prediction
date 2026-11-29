import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

#reading the csv data
url="https://raw.githubusercontent.com/amankharwal/Website-data/master/tips.csv"
data = pd.read_csv(url)


# fig1=px.scatter(data, x="total_bill", y="tip", title="Total bill vs tip")
# fig1.show()
# fig2=px.box(data, x="day", y="tip", title="Tips by day")
# fig2.show()
# fig3=px.bar(data, x="size", y="tip", title="Average tip by size")
# fig3.show()
# fig4=px.pie(data, names="time", values="tip", title="Average tip by time")
# fig4.show()


#checking for rows with all the values missing
df_clean = data.dropna()

#separating the label column, encoding string variables
data_wy = df_clean.drop(columns=["tip"])
y = df_clean['tip']
encoded_df = pd.get_dummies(
    data_wy,
    columns=['day', 'time', 'sex', 'smoker'],
    drop_first=True
)
#splitting train and test sets 80/20
x_train,  x_test, y_train, y_test = train_test_split(encoded_df, y, test_size=0.2, random_state=42)
# print(x_train.shape)
# print(x_test.shape)
# print(y_train.shape)
# print(y_test.shape)

#creating a model of linear regression, fitting, and predicting
model = LinearRegression()
model.fit(x_train, y_train)
y_pred=model.predict(x_test)
print(model.score(x_test, y_test))
# print(y_pred)
# print(y_test)

#calculating absolute error in two methods
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print("MAE ", mae)
print("RMSE", rmse)
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

results.to_csv("predictions.csv", index=False)