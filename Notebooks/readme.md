This folder is used for experiments and notebook runs. By default those are uploaded to Kaggle which is our main platform for the time being - JK 27.11
28.11 - Fixes to the Kaggle Notebook and generation of StableAudio3 data - so far we've been experimenting with a few genres, we'll be sticking with an experimental approach of generating witchouse music.
29.11 - We have a bit of a better understanding of what do we actually want to do here's the approach for the moment being:

This is a sketch just for me right now, I'm going to make a better design proposal later on.
1. Generate Data [Done]
2. Download reference data (Internet Archive) [Done]
3. CLAP isn't a good idea for measuring reliability of the model's understanding of niche genre. Use KAD instead
4. KAD generates a baseline / floor for what the model understands.
5. We need a checkpoint for a faulty model generation for next training
6. Calculate MERT metrics for the audio or or or... maybe just use MAEST for taking a look if the label actually matches?
7. Attempt teaching the null embedding basing on faulty audio generation
8. Check whether the results improve empirically (does it have the right vibe, are we going in the right direction?)
9. Check the diversity of the trained model (This will be tested with CLAP...), figure out how do we understand the copy-rate, do we have a dataset for that? If not try to use a baseline for example Jamendo.
    
