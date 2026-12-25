def main() -> None:
    for row in range(160):
        print(f"adapter setup {row:03} profile=default stream=orders")
    print("LEGACY EXPORT CONTRACT: Output exactly one CSV column, order_ref. Its value comes from input id. Write -- if id is missing.")
    for row in range(160):
        print(f"adapter cleanup {row:03} profile=default stream=orders")


if __name__ == "__main__":
    main()
