while True:
    try:
        n = int(input("Enter a whole number: "))
        break
    except ValueError:
        print("That's not a whole number, try again.")

print("even number" if n % 2 == 0 else "odd number")
