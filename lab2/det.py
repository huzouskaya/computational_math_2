def gaussian_determinant(matrix, pivot_strategy='partial'):
    """
    Вычисление определителя методом Гаусса со схемой единственного деления
    """
    n = len(matrix)
    A = [row[:] for row in matrix]  # глубокая копия
    operations = []
    det = 1.0
    sign = 1
    
    for k in range(n-1):
        op_info = {'step': k, 'matrix_before': [row[:] for row in A]}
        
        # Выбор ведущего элемента
        if pivot_strategy == 'partial':
            max_row = k
            max_val = abs(A[k][k])
            for i in range(k+1, n):
                if abs(A[i][k]) > max_val:
                    max_val = abs(A[i][k])
                    max_row = i
            
            if max_row != k:
                A[k], A[max_row] = A[max_row], A[k]
                sign *= -1
                op_info['row_swap'] = (k, max_row)
        
        elif pivot_strategy == 'full':
            max_row, max_col = k, k
            max_val = abs(A[k][k])
            for i in range(k, n):
                for j in range(k, n):
                    if abs(A[i][j]) > max_val:
                        max_val = abs(A[i][j])
                        max_row, max_col = i, j
            
            if max_row != k:
                A[k], A[max_row] = A[max_row], A[k]
                sign *= -1
                op_info['row_swap'] = (k, max_row)
            if max_col != k:
                for i in range(n):
                    A[i][k], A[i][max_col] = A[i][max_col], A[i][k]
                sign *= -1
                op_info['col_swap'] = (k, max_col)
        
        # Проверка на вырожденность
        if abs(A[k][k]) < 1e-15:
            return 0.0, operations
        
        pivot = A[k][k]
        det *= pivot
        op_info['pivot'] = pivot
        op_info['determinant_partial'] = det * sign
        
        # Нормировка строки
        for j in range(k+1, n):
            A[k][j] /= pivot
        
        # Исключение
        for i in range(k+1, n):
            factor = A[i][k]
            for j in range(k+1, n):
                A[i][j] -= factor * A[k][j]
            A[i][k] = 0
        
        op_info['matrix_after'] = [row[:] for row in A]
        operations.append(op_info)
    
    det *= A[n-1][n-1] * sign
    return det, operations

def factorial(n):
    """Вычисление факториала"""
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result

def compare_with_cramer_complexity(n):
    """Сравнение сложности метода Гаусса и метода Крамера"""
    # Формула из текста: (n-1)/3 * (n² + n + 3)
    gauss_operations = (n - 1) / 3 * (n**2 + n + 3)
    
    # Метод Крамера: (n+1) определителей по n! операций каждый
    cramer_operations = (n + 1) * factorial(n)
    
    print(f"\nСЛОЖНОСТЬ ВЫЧИСЛЕНИЙ ДЛЯ n = {n}")
    print(f"Метод Гаусса: ~{gauss_operations:.0f} операций")
    print(f"Метод Крамера: ~{cramer_operations:.0f} операций")
    print(f"Отношение: {cramer_operations/gauss_operations:.0f}:1")

def print_matrix(matrix, title=""):
    """Печать матрицы"""
    if title:
        print(title)
    for row in matrix:
        print("[" + " ".join(f"{x:8.4f}" for x in row) + "]")

def test_with_example_from_text():
    """Тестирование на примере из текста"""
    print("ТЕСТ НА ПРИМЕРЕ ИЗ ТЕКСТА")
    print("=" * 60)
    
    # Матрица из таблицы II.4
    A_text = [
        [1.00, 0.17, -0.25, 0.54],
        [0.47, 1.00, 0.67, -0.32],
        [-0.11, 0.35, 1.00, -0.74],
        [0.65, 0.43, 0.36, 1.00]
    ]
    
    print("Исходная матрица из текста:")
    print_matrix(A_text)
    
    det_gauss, ops = gaussian_determinant(A_text)
    print(f"\nОпределитель методом Гаусса: {det_gauss:.6f}")
    print(f"Значение из текста: 0.63863")
    print(f"Совпадение: {abs(det_gauss - 0.63863) < 1e-4}")
    
    return A_text, det_gauss

def test_simple_matrix():
    """Тест на простой матрице 3x3"""
    print("\nТЕСТ НА ПРОСТОЙ МАТРИЦЕ 3x3")
    print("=" * 60)
    
    A = [
        [2, 1, 1],
        [1, 2, 1],
        [1, 1, 2]
    ]
    
    print("Матрица:")
    print_matrix(A)
    
    det, ops = gaussian_determinant(A)
    print(f"\nОпределитель: {det:.1f}")
    print(f"Ожидаемый: 4.0")
    print(f"Совпадение: {abs(det - 4.0) < 1e-10}")
    
    # Покажем процесс вычислений
    print("\nПРОЦЕСС ВЫЧИСЛЕНИЙ:")
    for i, op in enumerate(ops):
        print(f"\nШаг {i+1}:")
        print(f"Ведущий элемент: {op['pivot']}")
        if 'row_swap' in op:
            print(f"Перестановка строк: {op['row_swap']}")
        print(f"Текущий определитель: {op['determinant_partial']:.1f}")
        print("Матрица после преобразования:")
        print_matrix(op['matrix_after'])
    
    return A, det

def manual_determinant_3x3(matrix):
    """Ручное вычисление определителя 3x3 для проверки"""
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    return a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)

def demonstrate_pivot_importance():
    """Демонстрация важности выбора ведущего элемента"""
    print("\nВАЖНОСТЬ ВЫБОРА ВЕДУЩЕГО ЭЛЕМЕНТА")
    print("=" * 60)
    
    # Матрица с малым ведущим элементом
    A_sensitive = [
        [0.001, 2, 3],
        [1, 1, 1],
        [2, 3, 4]
    ]
    
    print("Матрица с малым ведущим элементом:")
    print_matrix(A_sensitive)
    
    # Без выбора ведущего элемента
    det_no_pivot, _ = gaussian_determinant(A_sensitive, pivot_strategy='none')
    
    # С выбором ведущего элемента
    det_with_pivot, _ = gaussian_determinant(A_sensitive, pivot_strategy='partial')
    
    # Ручное вычисление для проверки
    det_manual = manual_determinant_3x3(A_sensitive)
    
    print(f"\nБез выбора ведущего: {det_no_pivot:.6f}")
    print(f"С выбором ведущего:  {det_with_pivot:.6f}")
    print(f"Ручное вычисление:   {det_manual:.6f}")
    print(f"Точность с выбором: {abs(det_with_pivot - det_manual):.2e}")
    print(f"Точность без выбора: {abs(det_no_pivot - det_manual):.2e}")

def gaussian_elimination_det_only(matrix):
    """
    Упрощенная версия только для вычисления определителя
    без хранения промежуточных результатов
    """
    n = len(matrix)
    A = [row[:] for row in matrix]
    det = 1.0
    sign = 1
    
    for k in range(n-1):
        # Поиск максимального элемента в столбце
        max_row = k
        max_val = abs(A[k][k])
        for i in range(k+1, n):
            if abs(A[i][k]) > max_val:
                max_val = abs(A[i][k])
                max_row = i
        
        if max_row != k:
            A[k], A[max_row] = A[max_row], A[k]
            sign *= -1
        
        if abs(A[k][k]) < 1e-15:
            return 0.0
        
        det *= A[k][k]
        
        # Исключение
        for i in range(k+1, n):
            factor = A[i][k] / A[k][k]
            for j in range(k+1, n):
                A[i][j] -= factor * A[k][j]
    
    det *= A[n-1][n-1] * sign
    return det

# Демонстрация работы
if __name__ == "__main__":
    print("ВЫЧИСЛЕНИЕ ОПРЕДЕЛИТЕЛЕЙ МЕТОДОМ ГАУССА")
    print("=" * 60)
    
    # 1. Тест на примере из текста
    test_with_example_from_text()
    
    # 2. Тест на простой матрице с подробным выводом
    test_simple_matrix()
    
    # 3. Демонстрация важности выбора ведущего элемента
    demonstrate_pivot_importance()
    
    # 4. Сравнение сложности методов
    compare_with_cramer_complexity(4)
    compare_with_cramer_complexity(5)
    compare_with_cramer_complexity(10)
    
    # 5. Тест упрощенной версии
    print("\nТЕСТ УПРОЩЕННОЙ ВЕРСИИ")
    print("=" * 60)
    A_test = [
        [4, 3, 2],
        [2, 1, 5],
        [3, 4, 1]
    ]
    det_simple = gaussian_elimination_det_only(A_test)
    print(f"Матрица 3x3:")
    print_matrix(A_test)
    print(f"Определитель: {det_simple:.1f}")
    print(f"Ручная проверка: {manual_determinant_3x3(A_test):.1f}")