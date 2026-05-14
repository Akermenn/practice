from ui_main import App
import logging

if __name__ == "__main__":
    print("Запуск АРМ Оператора (Индустрия 4.0)...")

    try:
        app = App()
        app.mainloop()
    except Exception as e:
        print(f"Критическая ошибка при запуске: {e}")
        logging.error(f"Критическая ошибка при запуске: {e}")