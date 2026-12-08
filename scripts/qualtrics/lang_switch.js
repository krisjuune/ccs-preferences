Qualtrics.SurveyEngine.addOnUnload(function()
{
	/*Place your JavaScript here to run when the page is unloaded*/
	var lang = Qualtrics.SurveyEngine.getEmbeddedData('SelectedLanguage');
	jQuery('#Q_lang').val(lang);
	jQuery('#Q_lang').trigger("change");


});