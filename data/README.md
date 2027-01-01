# data

Texts and dictionaries go here: the texts to train on and the dictionary made from them by bin/lm-tok, for example

```sh
bin/lm-tok data/text.txt data/my.bpe 8192
```

Nothing in this folder is kept in git except this file, so texts and dictionaries do not go to GitHub. A model works only with the dictionary it was trained with, so keep the dictionary together with the models.
