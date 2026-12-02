x = 2 #input
y_true = 10 #expected output
w = 3 #weight
b = 1 #bias
lr = 0.05 

y_pred = w * x + b
error = y_pred - y_true
loss = error ** 2

# Backward pass + weight update

grad_b = 2 * error
grad_w = 2 * error * x

w = w - lr * grad_w
b = b - lr * grad_b
