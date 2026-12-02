x = 2
y_true = 10

w = 3
b = 1

# Forward pass
y_pred = w * x + b

#  Loss (squared error: how wrong the guess is)
error = y_pred - y_true
loss = error ** 2

print("y_pred =", y_pred)
print("loss =", loss)