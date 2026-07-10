import numpy as np
from scipy.optimize import minimize, minimize_scalar

# =========================
# ФУНКЦІЯ ЗА ЗАМОВЧУВАННЯМ
# =========================
def default_function(v):
    x, y = v
    return x**2 + 4*y**2 - 3*x + y + 1

# =========================
# ЧИСЕЛЬНИЙ ГРАДІЄНТ
# =========================
def grad(f, v, h=1e-6):
    g = np.zeros(len(v))
    for i in range(len(v)):
        v1 = v.copy()
        v2 = v.copy()
        v1[i] += h
        v2[i] -= h
        g[i] = (f(v1) - f(v2)) / (2*h)
    return g

# =========================
# НАСТУПНА ТОЧКА
# =========================
def next_p(f, x, a):
    d = -grad(f, x)
    return x + a * d

def next_pc(x, i, a):
    n = len(x)
    direction = np.zeros(n)
    direction[i % n] = 1
    return x + a * direction

# =========================
# МЕТОДИ
# =========================
def steepest_const_step(f, x0, alpha, eps):
    x0 = np.array(x0, dtype=float)
    x1 = next_p(f, x0, alpha)
    i = 0
    print(i, ": x =", x0, "f =", f(x0), "grad =", grad(f, x0))
    while np.linalg.norm(x1 - x0) >= eps:
        x0 = x1
        i += 1
        x1 = next_p(f, x0, alpha)
        print(i, ": x =", x1, "f =", f(x1), "grad =", grad(f, x1))
        if i >= 100: break
    return x1

def steepest_variable_step(f, x0, eps):
    x0 = np.array(x0, dtype=float)
    i = 0
    while True:
        def phi(a):
            return f(next_p(f, x0, a))
        a = minimize_scalar(phi).x
        if abs(a) >= 1: a = 0.05
        x1 = next_p(f, x0, a)
        print(f"\nІтерація {i}: a = {a}, x = {x1}, f = {f(x1)}, grad = {grad(f, x1)}")
        if np.linalg.norm(x1 - x0) < eps: break
        x0 = x1
        i += 1
        if i >= 100: break
    return x1

def coordinate_descent(f, x0, eps):
    x0 = np.array(x0, dtype=float)
    i = 0
    n = len(x0)
    while True:
        def phi(a):
            return f(next_pc(x0, i, a))
        a = minimize_scalar(phi).x
        x1 = next_pc(x0, i, a)
        print(f"\nІтерація {i}: x = {x1}, f = {f(x1)}, a = {a}")
        if (np.linalg.norm(x1 - x0) < eps) and (abs(f(x1) - f(x0)) < eps): break
        x0 = x1
        i += 1
        if i >= 100: break
    return x1

def scipy_check(f):
    x0 = np.array([1, 2])
    res = minimize(f, x0)
    print("Result:", res.x)
    print("f(x) =", res.fun)

# =========================
# МЕНЮ
# =========================
if __name__ == "__main__":
    current_function = default_function

    while True:
        print("\nMENU")
        print("Current function:", current_function.__name__)
        print("1 - Steepest descent (constant step)")
        print("2 - Steepest descent (variable step)")
        print("3 - Coordinate descent")
        print("4 - Check with scipy minimize")
        print("5 - Input new function")
        print("0 - Exit")

        try:
            choice = int(input("Choose: "))
        except ValueError:
            print("Введи число!")
            continue

        if choice == 1 or choice == 2 or choice == 3:
            try:
                x0 = float(input("x0 (default 1): ") or 1)
                y0 = float(input("y0 (default 2): ") or 2)
                eps = float(input("eps (default 1e-6): ") or 1e-6)
                if choice == 1:
                    alpha = float(input("alpha (default 0.1): ") or 0.1)
                    res = steepest_const_step(current_function, [x0, y0], alpha, eps)
                elif choice == 2:
                    res = steepest_variable_step(current_function, [x0, y0], eps)
                else:
                    res = coordinate_descent(current_function, [x0, y0], eps)
                print("Result:", res)
            except Exception as e:
                print("Помилка при обчисленнях:", e)

        elif choice == 4:
            try:
                scipy_check(current_function)
            except Exception as e:
                print("Помилка при scipy:", e)

        elif choice == 5:
            user_input = input("Введи функцію від x,y (наприклад: x**2 + 4*y**2 - 3*x + y + 1), або Enter для дефолтної: ")
            if user_input.strip() == "":
                current_function = default_function
            else:
                try:
                    # Безпечний eval
                    def user_func(v):
                        x, y = v
                        return eval(user_input, {"x": x, "y": y, "np": np})
                    # Перевірка на помилку
                    user_func([1, 2])
                    current_function = user_func
                except Exception as e:
                    print("Помилка у функції, залишаємо попередню:", e)

        elif choice == 0:
            break
        else:
            print("Error!")