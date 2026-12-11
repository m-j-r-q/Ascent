from dataclasses import dataclass


@dataclass
class Book:
    title: str
    author: str
    pages: int = 100  # Default values work just like regular function arguments

class Books:
    def __init__(self, title, author, pages):
        self.title = title
        self.author = author
        self.pages = pages

    def __repr__(self):
        return f"{self.title}, {self.author}, {self.pages}"

    def __eq__(self, value):
        return (self.title, self.author, self.pages) == (value.title, value.author, value.pages)
        

# 1. Uses the generated __init__()
b1 = Book("Dune", "Frank Herbert", 413)
b2 = Book("Dune", "Frank Herbert", 413)

# 2. Uses the generated __repr__()
print(b1)
print(b2)
print(b1 == b2)
# Output: Book(title='Dune', author='Frank Herbert', pages=412)
