import re


def clean_text(raw_text):

    # Remove unwanted carriage returns
    text = raw_text.replace("\r", "\n")

    # Remove extra spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove spaces at the beginning and end
    text = text.strip()

    return text


if __name__ == "__main__":

    sample_text = """
    Invoice   #BCEABEO


    Amount paid     $10.00
    """

    cleaned = clean_text(sample_text)

    print(cleaned)


