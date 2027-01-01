# About

This project is a collection of pedagogical blog posts exploring generic programming and algorithmic mathematics, inspired by Alex Stepanov's principles.

## Author

**Alex Towell**

- Blog: [metafunctor.com](https://metafunctor.com)
- GitHub: [github.com/queelius](https://github.com/queelius)
- Email: [lex@metafunctor.com](mailto:lex@metafunctor.com)

## Repository

Source code is available at [github.com/queelius/stepanov](https://github.com/queelius/stepanov).

Mirror: [queelius.github.io/metafunctor](https://queelius.github.io/metafunctor)

## Building

```bash
# Configure and build
cmake -B build
cmake --build build

# Run all tests
ctest --test-dir build

# Serve this site locally
mkdir -p docs/post && cp -r post/*-stepanov docs/post/
mkdocs serve
```

## Contributing

Contributions are welcome. Each post should:

- Demonstrate one core idea
- Be self-contained (~100-400 lines)
- Include tests
- Follow the algebraic design pattern

## License

MIT
